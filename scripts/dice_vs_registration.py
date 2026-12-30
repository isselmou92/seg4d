"""Per-frame Dice between SAM3 (or MedSAM2) results and the registration masks.

Compares one organ of the seg4d dynamic results with the deformable image
registration (DIR) masks, frame by frame, for every 2D dynamic sequence in
the mask -> session mapping. Writes:

    <out_dir>/per_frame_dice.csv       one row per session / sequence / frame
    <out_dir>/per_sequence_summary.csv one row per session / sequence
    <out_dir>/plots/<patient>.png      Dice over time, one panel per session
    <out_dir>/plots/summary_by_sequence.png

Inputs
------
* ``--mapping``  nimv_masks_external_IA/mask_to_session_mapping.csv
* ``--masks_dir`` folder with the nimv_mask_*.nii registration masks
* ``--results_root`` local copy of the results, laid out like the cluster:
  ``<results_root>/<session>/<results_name>/<sequence>/<organ>.nii.gz``.
  Pass ``--fetch HOST:DATA_ROOT`` to download exactly those files over SSH
  first (e.g. ``--fetch muw:ai_segmentation/data``).

Grids: results and masks are compared voxel by voxel when their shape and
header agree (the normal case for seg4d outputs). Otherwise the result is
resampled onto the mask's grid through the headers (nearest neighbour) and
the row is flagged ``grid=resampled``.

Frames: evaluation starts at ``--start_frame`` (default 2: frame 1 is the
seed frame of the frame-1 seeded run and agrees by construction; frame 0 is
not tracked). The seed frame's Dice is reported separately as a sanity check.

Example::

    python scripts/dice_vs_registration.py \\
        --fetch muw:ai_segmentation/data --results_root dice_input \\
        --results_name results_sam3_maskseed_f1 --organ kidney_right \\
        --mapping nimv_masks_external_IA/mask_to_session_mapping.csv \\
        --masks_dir nimv_masks_external_IA/external_IA --out_dir dice_results
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from collections import defaultdict

import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass, map_coordinates

NAME_RE = re.compile(r"nimv_mask_(\d+)_(\d)_(\d)_(\d)_(\d)_\d+_.*\.nii(\.gz)?$")
SEQ_TYPES = ("60_SAG", "60_COR", "FB_SAG", "FB_COR")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_pairs(mapping_csv: str) -> list[dict]:
    """Dynamic-sequence rows of the mapping: one reference mask per sequence."""
    pairs = []
    with open(mapping_csv, newline="") as f:
        for r in csv.DictReader(f):
            m = NAME_RE.match(r["mask_file"])
            if not m or m.group(4) not in ("2", "3"):
                continue
            pairs.append({
                "mask_file": r["mask_file"],
                "session": r["cluster_session"],
                "patient": r["patient"],
                "mr": r["mr"],
                "condition": r["condition"],
                "sequence": r["dicom_folder"].replace("_clean", ""),
            })
    return pairs


def fetch(remote: str, results_root: str, results_name: str, organ: str, sessions: list[str]) -> None:
    """Download <session>/<results_name>/*/<organ>.nii.gz for each session via ssh + tar."""
    host, _, data_root = remote.partition(":")
    if not host or not data_root:
        sys.exit("--fetch must look like HOST:DATA_ROOT, e.g. muw:ai_segmentation/data")
    os.makedirs(results_root, exist_ok=True)
    pattern = " ".join(f"{s}/{results_name}/*/{organ}.nii.gz" for s in sorted(set(sessions)))
    remote_cmd = f"cd {data_root} && tar cf - $(ls -d {pattern} 2>/dev/null)"
    print(f"Fetching {organ} results ({results_name}) for {len(set(sessions))} sessions from {host} ...")
    ssh = subprocess.Popen(["ssh", "-o", "BatchMode=yes", host, remote_cmd], stdout=subprocess.PIPE)
    tar = subprocess.run(["tar", "xf", "-", "-C", results_root], stdin=ssh.stdout)
    ssh.stdout.close()
    if ssh.wait() != 0 or tar.returncode != 0:
        sys.exit("Download failed (ssh or tar returned an error).")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def resample_to(result: nib.Nifti1Image, reference: nib.Nifti1Image) -> np.ndarray:
    """Nearest-neighbour resampling of a (x, y, t) result onto the reference grid.

    The in-plane position comes from the headers; axis 2 is time, matched by
    frame index.
    """
    data = np.asanyarray(result.dataobj) > 0
    ref_shape = reference.shape
    ii, jj = np.meshgrid(np.arange(ref_shape[0]), np.arange(ref_shape[1]), indexing="ij")
    world = reference.affine @ np.stack([ii.ravel(), jj.ravel(), np.zeros(ii.size), np.ones(ii.size)])
    vox = np.linalg.inv(result.affine) @ world
    n = min(data.shape[2], ref_shape[2])
    out = np.zeros(ref_shape[:2] + (n,), dtype=bool)
    for t in range(n):
        out[:, :, t] = map_coordinates(data[:, :, t].astype(np.uint8), vox[:2], order=0,
                                       mode="constant").reshape(ref_shape[:2]) > 0
    return out


def frame_metrics(a: np.ndarray, b: np.ndarray, spacing: tuple[float, float]) -> tuple[float, int, int, float]:
    """Dice, area a, area b, centroid distance (mm) for two 2D masks."""
    sa, sb = int(a.sum()), int(b.sum())
    if sa + sb == 0:
        return float("nan"), 0, 0, float("nan")
    dice = 2.0 * int((a & b).sum()) / (sa + sb)
    if sa and sb:
        d = (np.array(center_of_mass(a)) - np.array(center_of_mass(b))) * np.array(spacing)
        dist = float(np.linalg.norm(d))
    else:
        dist = float("nan")
    return dice, sa, sb, dist


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate(args) -> tuple[list[dict], list[dict]]:
    frames_out, summary = [], []
    for p in load_pairs(args.mapping):
        if args.sessions and p["session"] not in args.sessions:
            continue
        res_path = os.path.join(args.results_root, p["session"], args.results_name,
                                p["sequence"], f"{args.organ}.nii.gz")
        row = {**{k: p[k] for k in ("session", "patient", "mr", "condition", "sequence", "mask_file")},
               "organ": args.organ}
        if not os.path.exists(res_path):
            summary.append({**row, "status": "no result"})
            continue

        ref_img = nib.load(os.path.join(args.masks_dir, p["mask_file"]))
        ref = np.asanyarray(ref_img.dataobj) > 0
        res_img = nib.load(res_path)
        if res_img.shape[:2] == ref_img.shape[:2] and np.allclose(res_img.affine, ref_img.affine, atol=1e-3):
            res, grid = np.asanyarray(res_img.dataobj) > 0, "same"
        else:
            res, grid = resample_to(res_img, ref_img), "resampled"

        n = min(res.shape[2], ref.shape[2])
        spacing = tuple(float(z) for z in ref_img.header.get_zooms()[:2])
        seed = frame_metrics(res[:, :, args.seed_frame], ref[:, :, args.seed_frame], spacing)[0] \
            if args.seed_frame < n else float("nan")
        dices = []
        for t in range(args.start_frame, n):
            d, a_res, a_ref, dist = frame_metrics(res[:, :, t], ref[:, :, t], spacing)
            dices.append(d)
            frames_out.append({**row, "frame": t, "dice": round(d, 5), "area_result_px": a_res,
                               "area_reference_px": a_ref,
                               "centroid_distance_mm": round(dist, 3) if dist == dist else ""})
        v = np.array(dices, dtype=float)
        status = "ok" if n == ref.shape[2] == res.shape[2] else f"incomplete ({res.shape[2]} of {ref.shape[2]} frames)"
        summary.append({
            **row, "status": status, "grid": grid,
            "seed_frame_dice": round(seed, 4),
            "frames_evaluated": int(np.sum(~np.isnan(v))),
            "dice_mean": round(float(np.nanmean(v)), 4) if v.size else "",
            "dice_median": round(float(np.nanmedian(v)), 4) if v.size else "",
            "dice_std": round(float(np.nanstd(v)), 4) if v.size else "",
            "dice_p5": round(float(np.nanpercentile(v, 5)), 4) if v.size else "",
            "dice_min": round(float(np.nanmin(v)), 4) if v.size else "",
            "frames_dice_below_0_5": int(np.sum(v < 0.5)),
        })
        print(f"  {p['session']:16s} {p['sequence']:10s} {status:12s} grid {grid:9s} "
              f"seed {seed:.3f}  mean {summary[-1]['dice_mean']}")
    return frames_out, summary


def write_csv(path: str, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plot(frames: list[dict], summary: list[dict], out_dir: str, organ: str, start_frame: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    colors = {"60_SAG": "#1f77b4", "60_COR": "#ff7f0e", "FB_SAG": "#2ca02c", "FB_COR": "#d62728"}

    series: dict[str, dict[str, dict[str, tuple[list, list]]]] = defaultdict(lambda: defaultdict(dict))
    for r in frames:
        s = series[r["patient"]][r["session"]].setdefault(r["sequence"], ([], []))
        s[0].append(r["frame"]); s[1].append(r["dice"])

    for patient, sessions in sorted(series.items()):
        names = sorted(sessions)
        fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.6 * len(names)), sharex=True, squeeze=False)
        for ax, sess in zip(axes[:, 0], names):
            for seq, (t, d) in sorted(sessions[sess].items()):
                ax.plot(t, d, lw=0.8, color=colors.get(seq[:6], "k"), label=seq)
            ax.set_ylim(0, 1); ax.set_ylabel("Dice"); ax.grid(alpha=0.3)
            ax.set_title(sess, fontsize=10, loc="left"); ax.legend(fontsize=8, ncol=4, loc="lower right")
        axes[-1, 0].set_xlabel(f"frame (evaluated from {start_frame})")
        fig.suptitle(f"{patient}: {organ}, SAM3 vs registration mask", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f"{patient}.png"), dpi=110)
        plt.close(fig)

    data = [[s["dice_mean"] for s in summary if s.get("dice_mean") not in (None, "")
             and s["sequence"].startswith(t) and s["status"] == "ok"] for t in SEQ_TYPES]
    fig, ax = plt.subplots(figsize=(7, 4))
    try:
        ax.boxplot(data, tick_labels=SEQ_TYPES, showmeans=True)   # matplotlib >= 3.9
    except TypeError:
        ax.boxplot(data, labels=SEQ_TYPES, showmeans=True)        # older matplotlib
    for i, vals in enumerate(data, start=1):
        ax.scatter(np.random.default_rng(0).normal(i, 0.05, len(vals)), vals, s=10, alpha=0.6, color="k")
    ax.set_ylabel("mean Dice per sequence"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"{organ}: SAM3 vs registration, frames {start_frame}+ (complete sequences)")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "summary_by_sequence.png"), dpi=110); plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--masks_dir", required=True)
    ap.add_argument("--results_root", required=True)
    ap.add_argument("--results_name", default="results_sam3_maskseed_f1")
    ap.add_argument("--organ", default="kidney_right", choices=("liver", "kidney_right", "kidney_left"))
    ap.add_argument("--out_dir", default="dice_results")
    ap.add_argument("--start_frame", type=int, default=2, help="First evaluated frame (default 2)")
    ap.add_argument("--seed_frame", type=int, default=1, help="Seed frame, reported separately (default 1)")
    ap.add_argument("--sessions", nargs="*", default=None, help="Only these sessions")
    ap.add_argument("--fetch", default=None, help="HOST:DATA_ROOT to download results from first")
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args(argv)

    if args.fetch:
        sessions = [p["session"] for p in load_pairs(args.mapping)]
        if args.sessions:
            sessions = [s for s in sessions if s in args.sessions]
        fetch(args.fetch, args.results_root, args.results_name, args.organ, sessions)

    frames, summary = evaluate(args)
    os.makedirs(args.out_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, "per_frame_dice.csv"), frames)
    write_csv(os.path.join(args.out_dir, "per_sequence_summary.csv"), summary)
    if frames and not args.no_plots:
        plot(frames, summary, args.out_dir, args.organ, args.start_frame)

    ok = [s for s in summary if s.get("status") == "ok"]
    means = np.array([s["dice_mean"] for s in ok], dtype=float)
    print(f"\n{len(summary)} sequences: {len(ok)} complete, "
          f"{sum(1 for s in summary if s.get('status', '').startswith('incomplete'))} incomplete, "
          f"{sum(1 for s in summary if s.get('status') == 'no result')} without result")
    if means.size:
        print(f"Per-sequence mean Dice (complete sequences): median {np.median(means):.3f}, "
              f"IQR {np.percentile(means, 25):.3f}-{np.percentile(means, 75):.3f}, min {means.min():.3f}")
    print(f"Written to {os.path.abspath(args.out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
