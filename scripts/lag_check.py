"""Check that SAM3 results and registration masks are aligned in time.

For each 2D dynamic sequence, shifts the SAM3 result by -L..+L frames against
the registration (DIR) mask and measures:

* mean Dice at each shift - if the series are aligned, Dice peaks at 0;
* the cross-correlation of the two organ-centre trajectories along the main
  motion direction (breathing), and the shift where it peaks;
* the motion amplitude (5th-95th percentile range along that direction) of
  both, to see whether SAM3 reproduces the size of the motion.

Positive lag = SAM3 lags behind the registration (SAM3 frame t+k matches
registration frame t).

Writes ``<out_dir>/lag_check.csv`` and ``<out_dir>/plots/lag_check.png``.

Example::

    python scripts/lag_check.py --results_root dice_input \\
        --results_name results_sam3_maskseed_f1 --organ kidney_right \\
        --mapping nimv_masks_external_IA/mask_to_session_mapping.csv \\
        --masks_dir nimv_masks_external_IA/external_IA --out_dir dice_results
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dice_vs_registration import load_pairs  # noqa: E402


def crop_box(*vols: np.ndarray, margin: int = 5) -> tuple[slice, slice]:
    union = np.zeros(vols[0].shape[:2], dtype=bool)
    for v in vols:
        union |= v.any(axis=2)
    xs, ys = np.where(union)
    return (slice(max(xs.min() - margin, 0), xs.max() + margin + 1),
            slice(max(ys.min() - margin, 0), ys.max() + margin + 1))


def dice_at_shift(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Mean Dice of SAM3 frame t+k vs registration frame t."""
    T = a.shape[2]
    if k >= 0:
        aa, bb = a[:, :, k:], b[:, :, :T - k]
    else:
        aa, bb = a[:, :, :T + k], b[:, :, -k:]
    inter = (aa & bb).sum(axis=(0, 1))
    tot = aa.sum(axis=(0, 1)) + bb.sum(axis=(0, 1))
    valid = tot > 0
    return float(np.mean(2.0 * inter[valid] / tot[valid]))


def trajectory(v: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    out = np.full((v.shape[2], 2), np.nan)
    for t in range(v.shape[2]):
        if v[:, :, t].any():
            out[t] = np.array(center_of_mass(v[:, :, t])) * spacing
    return out


def xcorr_lag(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Shift k maximising corr(x[t+k], y[t]) (x = SAM3, y = registration)."""
    best = (0, -2.0)
    for k in range(-max_lag, max_lag + 1):
        if k >= 0:
            a, b = x[k:], y[:len(y) - k]
        else:
            a, b = x[:len(x) + k], y[-k:]
        ok = ~(np.isnan(a) | np.isnan(b))
        if ok.sum() < 10 or a[ok].std() == 0 or b[ok].std() == 0:
            continue
        r = float(np.corrcoef(a[ok], b[ok])[0, 1])
        if r > best[1]:
            best = (k, r)
    return best


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--masks_dir", required=True)
    ap.add_argument("--results_root", required=True)
    ap.add_argument("--results_name", default="results_sam3_maskseed_f1")
    ap.add_argument("--organ", default="kidney_right")
    ap.add_argument("--out_dir", default="dice_results")
    ap.add_argument("--start_frame", type=int, default=2)
    ap.add_argument("--max_lag", type=int, default=15)
    args = ap.parse_args(argv)

    rows = []
    for p in load_pairs(args.mapping):
        res_path = os.path.join(args.results_root, p["session"], args.results_name, p["sequence"], f"{args.organ}.nii.gz")
        if not os.path.exists(res_path):
            continue
        ref_img = nib.load(os.path.join(args.masks_dir, p["mask_file"]))
        res_img = nib.load(res_path)
        if res_img.shape != ref_img.shape or not np.allclose(res_img.affine, ref_img.affine, atol=1e-3):
            print(f"  skip {p['session']} {p['sequence']}: grid or frame count differs from the registration mask")
            continue
        s = args.start_frame
        ref = np.asanyarray(ref_img.dataobj)[:, :, s:] > 0
        res = np.asanyarray(res_img.dataobj)[:, :, s:] > 0
        bx, by = crop_box(ref, res)
        ref_c, res_c = ref[bx, by], res[bx, by]

        shifts = list(range(-args.max_lag, args.max_lag + 1))
        dices = [dice_at_shift(res_c, ref_c, k) for k in shifts]
        best_i = int(np.argmax(dices))

        spacing = np.array(ref_img.header.get_zooms()[:2], dtype=float)
        tr_ref, tr_res = trajectory(ref, spacing), trajectory(res, spacing)
        ok = ~np.isnan(tr_ref).any(axis=1)
        centred = tr_ref[ok] - tr_ref[ok].mean(axis=0)
        direction = np.linalg.svd(centred, full_matrices=False)[2][0]   # main motion direction
        proj_ref = (tr_ref - np.nanmean(tr_ref, axis=0)) @ direction
        proj_res = (tr_res - np.nanmean(tr_res, axis=0)) @ direction
        xlag, xr = xcorr_lag(proj_res, proj_ref, args.max_lag)
        amp_ref = float(np.nanpercentile(proj_ref, 95) - np.nanpercentile(proj_ref, 5))
        amp_res = float(np.nanpercentile(proj_res, 95) - np.nanpercentile(proj_res, 5))
        r0 = xcorr_lag_at(proj_res, proj_ref, 0)

        rows.append({
            "session": p["session"], "patient": p["patient"], "sequence": p["sequence"],
            "dice_lag0": round(dices[shifts.index(0)], 4),
            "best_dice_lag": shifts[best_i], "best_dice": round(dices[best_i], 4),
            "dice_gain_at_best_lag": round(dices[best_i] - dices[shifts.index(0)], 4),
            "trajectory_best_lag": xlag, "trajectory_corr_at_best": round(xr, 4),
            "trajectory_corr_lag0": round(r0, 4),
            "motion_amplitude_reg_mm": round(amp_ref, 2), "motion_amplitude_sam3_mm": round(amp_res, 2),
            "dice_by_lag": " ".join(f"{k}:{d:.4f}" for k, d in zip(shifts, dices)),
        })
        r = rows[-1]
        print(f"  {r['session']:16s} {r['sequence']:10s} Dice lag0 {r['dice_lag0']:.3f} best lag {r['best_dice_lag']:+d} "
              f"(+{r['dice_gain_at_best_lag']:.3f}) | trajectory lag {xlag:+d} r={xr:.3f} (lag0 r={r0:.3f}) | "
              f"amplitude reg {amp_ref:.1f} / SAM3 {amp_res:.1f} mm")

    os.makedirs(os.path.join(args.out_dir, "plots"), exist_ok=True)
    out_csv = os.path.join(args.out_dir, "lag_check.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for r in rows:
        pts = [tuple(map(float, x.split(":"))) for x in r["dice_by_lag"].split()]
        axes[0].plot([k for k, _ in pts], [d - r["dice_lag0"] for _, d in pts], color="k", alpha=0.15, lw=0.8)
    axes[0].axvline(0, color="r", lw=0.8); axes[0].set_xlabel("shift of SAM3 (frames)"); axes[0].set_ylabel("mean Dice minus Dice at shift 0")
    axes[0].set_title("Dice vs time shift (one line per sequence)")
    lags = [r["trajectory_best_lag"] for r in rows]
    axes[1].hist(lags, bins=np.arange(-args.max_lag - 0.5, args.max_lag + 1.5)); axes[1].set_xlabel("best trajectory lag (frames)")
    axes[1].set_ylabel("sequences"); axes[1].set_title("Lag of maximum trajectory correlation")
    a_ref = [r["motion_amplitude_reg_mm"] for r in rows]; a_res = [r["motion_amplitude_sam3_mm"] for r in rows]
    axes[2].scatter(a_ref, a_res, s=12); m = max(a_ref + a_res) * 1.05; axes[2].plot([0, m], [0, m], "r--", lw=0.8)
    axes[2].set_xlabel("registration motion amplitude (mm)"); axes[2].set_ylabel("SAM3 motion amplitude (mm)")
    axes[2].set_title("Motion amplitude, main direction (p5-p95)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "plots", "lag_check.png"), dpi=110)
    print(f"\nWritten {out_csv} and plots/lag_check.png")
    return 0


def xcorr_lag_at(x: np.ndarray, y: np.ndarray, k: int) -> float:
    ok = ~(np.isnan(x) | np.isnan(y))
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() >= 10 else float("nan")


if __name__ == "__main__":
    sys.exit(main())
