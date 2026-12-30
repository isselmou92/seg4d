"""Independent image-based check of organ motion in the 2D dynamic sequences.

Neither segmentation is ground truth, so this measures the organ's head-foot
motion from the images themselves and asks which segmentation follows it:

* The image patch around the organ on the seed frame (bounding box of the
  seed mask plus a small margin) is located in every frame by normalised
  cross-correlation, with sub-pixel refinement. Its shift, converted to
  head-foot millimetres, is the image motion.
* The head-foot position of the organ centre is computed for the
  registration (DIR) mask and for the SAM3 result.
* Per sequence: motion amplitude (2nd-98th percentile) of all three, the
  correlation of each segmentation with the image motion, and the RMS
  difference to the image motion (mm, after removing the median offset).

Both SAG and COR planes contain the head-foot axis, so the comparison is made
along RAS z for every sequence.

The registration masks are large, so the work is split in two steps:

1. Locally, where the masks are: write the registration trajectories::

       python scripts/image_motion_check.py reg-trajectories \\
           --mapping nimv_masks_external_IA/mask_to_session_mapping.csv \\
           --masks_dir nimv_masks_external_IA/external_IA --out reg_trajectories.json

2. Where the images, seed masks and results are (the cluster)::

       python scripts/image_motion_check.py run --data_root /path/to/data \\
           --reg_trajectories reg_trajectories.json \\
           --results_name results_sam3_maskseed_f1 --out_dir image_motion
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def centre_z(vol: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Head-foot (RAS z, mm) of the organ centre per frame; NaN where empty."""
    from scipy.ndimage import center_of_mass

    out = np.full(vol.shape[2], np.nan)
    for t in range(vol.shape[2]):
        if vol[:, :, t].any():
            c = center_of_mass(vol[:, :, t])
            out[t] = float((affine @ [c[0], c[1], 0, 1])[2])
    return out


# ---------------------------------------------------------------------------
# Step 1: registration trajectories (local)
# ---------------------------------------------------------------------------

def cmd_reg_trajectories(args) -> int:
    import nibabel as nib
    from dice_vs_registration import load_pairs

    out = {}
    for p in load_pairs(args.mapping):
        img = nib.load(os.path.join(args.masks_dir, p["mask_file"]))
        z = centre_z(np.asanyarray(img.dataobj) > 0, img.affine)
        out[f"{p['session']}/{p['sequence']}"] = {
            "mask_file": p["mask_file"], "affine": img.affine.tolist(),
            "shape": list(img.shape), "z": [None if np.isnan(v) else round(float(v), 4) for v in z],
        }
        print(f"  {p['session']:16s} {p['sequence']}")
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"{len(out)} trajectories -> {args.out}")
    return 0


# ---------------------------------------------------------------------------
# Step 2: image motion + comparison (cluster)
# ---------------------------------------------------------------------------

def track_patch(frames: list[str], seed_img_mask: np.ndarray, seed_frame: int,
                margin: int = 4, search: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Shift (rows, cols) of the seed-frame organ patch in every frame, and match scores."""
    from PIL import Image
    from skimage.feature import match_template

    load = lambda t: np.asarray(Image.open(frames[t]).convert("L"), dtype=np.float32)
    rr, cc = np.where(seed_img_mask)
    h, w = seed_img_mask.shape
    r0, r1 = max(rr.min() - margin, 0), min(rr.max() + margin + 1, h)
    c0, c1 = max(cc.min() - margin, 0), min(cc.max() + margin + 1, w)
    template = load(seed_frame)[r0:r1, c0:c1]
    sr0, sr1 = max(r0 - search, 0), min(r1 + search, h)
    sc0, sc1 = max(c0 - search, 0), min(c1 + search, w)

    def subpix(c, i):
        if 0 < i < len(c) - 1:
            d = c[i - 1] - 2 * c[i] + c[i + 1]
            return i + (0.5 * (c[i - 1] - c[i + 1]) / d if d else 0.0)
        return float(i)

    shifts, scores = np.zeros((len(frames), 2)), np.zeros(len(frames))
    for t in range(len(frames)):
        ncc = match_template(load(t)[sr0:sr1, sc0:sc1], template)
        i, j = np.unravel_index(np.argmax(ncc), ncc.shape)
        shifts[t] = (subpix(ncc[:, j], i) - (r0 - sr0), subpix(ncc[i, :], j) - (c0 - sc0))
        scores[t] = ncc[i, j]
    return shifts, scores


def cmd_run(args) -> int:
    import nibabel as nib

    reg = json.load(open(args.reg_trajectories))
    os.makedirs(args.out_dir, exist_ok=True)
    rows, traj = [], {}
    for key in sorted(reg):
        session, seq = key.split("/")
        sdir = os.path.join(args.data_root, session)
        res_path = os.path.join(sdir, args.results_name, seq, f"{args.organ}.nii.gz")
        smj = os.path.join(sdir, "seed_masks.json")
        jpg_dir = os.path.join(sdir, "nifti", seq, f"{seq}_frames_jpg")
        if not (os.path.exists(res_path) and os.path.exists(smj) and os.path.isdir(jpg_dir)):
            print(f"  skip {key}: missing result, seed_masks.json or frames"); continue
        frames = sorted(glob.glob(os.path.join(jpg_dir, "*.jpg")))
        r = reg[key]
        res_img = nib.load(res_path)
        if list(res_img.shape) != r["shape"] or len(frames) != r["shape"][2] \
                or not np.allclose(res_img.affine, np.array(r["affine"]), atol=1e-3):
            print(f"  skip {key}: grid or frame count differs from the registration mask"); continue
        cfg = json.load(open(smj)).get(seq, {}).get(args.organ)
        if not cfg:
            print(f"  skip {key}: no seed mask for {args.organ}"); continue
        seed_frame = int(cfg.get("frame", 0))
        seed_plane = np.asanyarray(nib.load(os.path.join(sdir, cfg["path"])).dataobj) > 0
        seed_plane = seed_plane[:, :, seed_frame] if seed_plane.ndim == 3 else seed_plane

        shifts, scores = track_patch(frames, seed_plane.T, seed_frame)
        A = res_img.affine
        z_img = np.array([(A[:3, :3] @ [dc, dr, 0])[2] for dr, dc in shifts])
        z_reg = np.array([np.nan if v is None else v for v in r["z"]], dtype=float)
        z_sam = centre_z(np.asanyarray(res_img.dataobj) > 0, A)

        T = slice(seed_frame + 1, len(frames))
        def rel(z):
            return z - np.nanmedian(z[T])
        def amp(z):
            return float(np.nanpercentile(z[T], 98) - np.nanpercentile(z[T], 2))
        def cmp(z):
            a, b = rel(z)[T], rel(z_img)[T]
            ok = ~(np.isnan(a) | np.isnan(b))
            if ok.sum() < 10 or a[ok].std() == 0 or b[ok].std() == 0:
                return float("nan"), float("nan")
            return float(np.corrcoef(a[ok], b[ok])[0, 1]), float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))

        r_reg, rms_reg = cmp(z_reg)
        r_sam, rms_sam = cmp(z_sam)
        row = {
            "session": session, "sequence": seq, "seed_frame": seed_frame,
            "match_score_median": round(float(np.median(scores[T])), 3),
            "match_score_p5": round(float(np.percentile(scores[T], 5)), 3),
            "amp_image_mm": round(amp(z_img), 2), "amp_registration_mm": round(amp(z_reg), 2),
            "amp_sam3_mm": round(amp(z_sam), 2),
            "corr_registration_image": round(r_reg, 3), "corr_sam3_image": round(r_sam, 3),
            "rms_registration_image_mm": round(rms_reg, 2), "rms_sam3_image_mm": round(rms_sam, 2),
        }
        rows.append(row)
        traj[key] = {k: [None if np.isnan(v) else round(float(v), 3) for v in rel(z)]
                     for k, z in (("image", z_img), ("registration", z_reg), ("sam3", z_sam))}
        print(f"  {session:16s} {seq:10s} match {row['match_score_median']:.2f} | amplitude image {row['amp_image_mm']:5.1f} "
              f"reg {row['amp_registration_mm']:5.1f} SAM3 {row['amp_sam3_mm']:5.1f} mm | r reg {r_reg:.3f} SAM3 {r_sam:.3f} "
              f"| RMS reg {rms_reg:.2f} SAM3 {rms_sam:.2f} mm", flush=True)

    with open(os.path.join(args.out_dir, "image_motion_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(args.out_dir, "image_motion_trajectories.json"), "w") as f:
        json.dump(traj, f)
    print(f"\n{len(rows)} sequences -> {args.out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("reg-trajectories", help="Step 1 (local): registration trajectories to JSON")
    a.add_argument("--mapping", required=True); a.add_argument("--masks_dir", required=True)
    a.add_argument("--out", default="reg_trajectories.json")
    b = sub.add_parser("run", help="Step 2 (cluster): image motion and comparison")
    b.add_argument("--data_root", required=True); b.add_argument("--reg_trajectories", required=True)
    b.add_argument("--results_name", default="results_sam3_maskseed_f1")
    b.add_argument("--organ", default="kidney_right"); b.add_argument("--out_dir", default="image_motion")
    args = ap.parse_args(argv)
    return cmd_reg_trajectories(args) if args.cmd == "reg-trajectories" else cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
