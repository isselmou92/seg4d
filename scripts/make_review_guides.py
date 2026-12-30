"""Build the per-patient 3D Slicer review guides for slicer_review/.

Combines the analysis outputs into, for every patient:

    slicer_review/<patient>/GUIDE.md            step-by-step review guide
    slicer_review/<patient>/review_frames.json  frames to check, used by load_case.py
    slicer_review/<patient>/per_frame_dice.csv  Dice per frame (frames 2+)

plus ``slicer_review/README.md`` (overview) and ``slicer_review/review_sheet.csv``
(one row per sequence, with empty columns for your own verdicts).

Inputs (defaults match this project): dice_results/per_sequence_summary.csv,
dice_results/per_frame_dice.csv, dice_results/lag_check.csv,
dice_results/image_motion/image_motion_check.csv and
image_motion_trajectories.json, and the masks already in slicer_review/.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REVIEW = os.path.join(ROOT, "slicer_review")
RES = os.path.join(ROOT, "dice_results")
SEQ_ORDER = ("60_SAG", "60_COR", "FB_SAG", "FB_COR")
LOAD_CMD = r'exec(open(r"C:\cursor_projects\seg4d\slicer_review\load_case.py").read())'


def rows(path):
    return list(csv.DictReader(open(path, newline=""))) if os.path.exists(path) else []


def seq_sort(seq):
    return next((i for i, p in enumerate(SEQ_ORDER) if seq.startswith(p)), 9), seq


def image_check_verdict(im):
    """Short verdict of the image-motion check for one sequence."""
    if not im:
        return "not available", False
    match, amp = float(im["match_score_median"]), float(im["amp_image_mm"])
    reliable = match >= 0.8 or (match >= 0.5 and amp >= 2)
    if not reliable:
        return f"image tracking unreliable (match {match:.2f})", False
    rr, rs = float(im["corr_registration_image"]), float(im["corr_sam3_image"])
    ar, asam = float(im["amp_registration_mm"]) / max(amp, 1e-6), float(im["amp_sam3_mm"]) / max(amp, 1e-6)
    parts = [f"image moves {amp:.1f} mm; registration {im['amp_registration_mm']} mm (r={rr:.2f}), SAM3 {im['amp_sam3_mm']} mm (r={rs:.2f})"]
    if amp < 2 and max(float(im["amp_registration_mm"]), float(im["amp_sam3_mm"])) > 4:
        parts.append("kidney nearly still in the images, but a mask shows motion")
    elif ar < 0.75 and abs(asam - 1) < 0.2:
        parts.append("registration shows clearly less motion than the image")
    elif asam < 0.75 and abs(ar - 1) < 0.2:
        parts.append("SAM3 shows clearly less motion than the image")
    if rr < 0.8 <= rs:
        parts.append("registration does not follow the image rhythm")
    elif rs < 0.8 <= rr:
        parts.append("SAM3 does not follow the image rhythm")
    return "; ".join(parts), True


def main() -> int:
    summary = {(r["session"], r["sequence"]): r for r in rows(os.path.join(RES, "per_sequence_summary.csv"))}
    lag = {(r["session"], r["sequence"]): r for r in rows(os.path.join(RES, "lag_check.csv"))}
    imc = {(r["session"], r["sequence"]): r for r in rows(os.path.join(RES, "image_motion", "image_motion_check.csv"))}
    traj_path = os.path.join(RES, "image_motion", "image_motion_trajectories.json")
    traj = json.load(open(traj_path)) if os.path.exists(traj_path) else {}
    per_frame = defaultdict(list)
    for r in rows(os.path.join(RES, "per_frame_dice.csv")):
        per_frame[r["patient"]].append(r)

    patients = sorted(d for d in os.listdir(REVIEW) if d.startswith("PN") and os.path.isdir(os.path.join(REVIEW, d)))
    sheet, overview = [], []
    for patient in patients:
        frames_json, sections, table = {}, [], []
        sessions = sorted(s for s in os.listdir(os.path.join(REVIEW, patient)) if os.path.isdir(os.path.join(REVIEW, patient, s)))
        for session in sessions:
            sdir = os.path.join(REVIEW, patient, session)
            seqs = sorted({f.split("_registration")[0] for f in os.listdir(sdir) if "_registration_" in f}, key=seq_sort)
            for seq in seqs:
                key = (session, seq)
                reg_img = nib.load(os.path.join(sdir, f"{seq}_registration_kidney_right.nii.gz"))
                reg = np.asanyarray(reg_img.dataobj) > 0
                sam = np.asanyarray(nib.load(os.path.join(sdir, f"{seq}_sam3_kidney_right.nii.gz")).dataobj) > 0
                A = reg_img.affine
                zof = lambda v, t: float((A @ [*center_of_mass(v[:, :, t]), t, 1])[2]) if v[:, :, t].any() else np.nan
                c1 = center_of_mass(reg[:, :, 1])
                off0 = float(np.linalg.norm((np.array(center_of_mass(reg[:, :, 0])) - c1) * np.array(reg_img.header.get_zooms()[:2])))
                n = min(reg.shape[2], sam.shape[2])
                zr = np.array([zof(reg, t) for t in range(n)])
                zs = np.array([zof(sam, t) for t in range(n)])
                T = np.arange(2, n)
                s = summary.get(key, {})
                pf = [r for r in per_frame[patient] if r["session"] == session and r["sequence"] == seq]
                dice_by_frame = {int(r["frame"]): float(r["dice"]) for r in pf}
                worst = min(dice_by_frame, key=dice_by_frame.get) if dice_by_frame else None
                exh = int(T[np.nanargmax(zr[2:])]); inh = int(T[np.nanargmin(zr[2:])])
                gap = np.abs(zr[2:] - zs[2:]); maxgap = int(T[np.nanargmax(gap)])
                key_frames = []
                if off0 > 5:
                    key_frames.append((f"frame 0: registration mask sits {off0:.0f} mm away from frame 1 (SAM3 not tracked on frame 0) - does it lie on the kidney?", 0))
                key_frames += [
                    ("seed frame: both outlines identical - do they lie on the kidney?", 1),
                    (f"registration full exhale (kidney highest)", exh),
                    (f"registration full inhale (kidney lowest)", inh),
                    (f"largest head-foot gap between the two outlines ({np.nanmax(gap):.1f} mm)", maxgap),
                ]
                if worst is not None:
                    key_frames.append((f"lowest Dice", worst))
                tj = traj.get(f"{session}/{seq}")
                verdict, reliable = image_check_verdict(imc.get(key))
                if tj and reliable:
                    zi = np.array([np.nan if v is None else v for v in tj["image"]])
                    key_frames.append(("image-motion full exhale", int(T[np.nanargmax(zi[2:n])])))
                    key_frames.append(("image-motion full inhale", int(T[np.nanargmin(zi[2:n])])))
                notes = []
                if s.get("status", "ok") != "ok":
                    notes.append(f"incomplete sequence: {s.get('status')} - SAM3 and image have fewer frames than the registration mask")
                if off0 > 5:
                    notes.append(f"registration frame 0 is offset by {off0:.1f} mm (known issue in 50 of 104 sequences); evaluation starts at frame 2")
                if "unreliable" not in verdict and verdict != "not available":
                    notes.append("image check: " + verdict)
                ctr = [round(float(c1[0]), 1), round(float(c1[1]), 1), 1]
                frames_json[f"{session}/{seq}"] = {"seed_frame": 1, "kidney_centre_voxel": ctr,
                                                   "key_frames": key_frames, "notes": notes}
                lg = lag.get(key, {})
                im = imc.get(key, {})
                rowd = {
                    "patient": patient, "session": session, "sequence": seq,
                    "dice_mean_f2": s.get("dice_mean", ""), "dice_p5": s.get("dice_p5", ""), "dice_min": s.get("dice_min", ""),
                    "worst_frame": worst if worst is not None else "",
                    "registration_frame0_offset_mm": round(off0, 1),
                    "trajectory_corr": lg.get("trajectory_corr_lag0", ""),
                    "motion_image_mm": im.get("amp_image_mm", "") if reliable else "", "motion_registration_mm": im.get("amp_registration_mm", lg.get("motion_amplitude_reg_mm", "")),
                    "motion_sam3_mm": im.get("amp_sam3_mm", lg.get("motion_amplitude_sam3_mm", "")),
                    "image_check": verdict,
                    "your_registration_on_anatomy (good/partly/poor)": "", "your_sam3_on_anatomy (good/partly/poor)": "",
                    "your_better_method": "", "your_notes": "",
                }
                sheet.append(rowd)
                table.append(rowd)
                kf = "\n".join(f"   - `go({f})` - {lab}" for lab, f in key_frames)
                nt = "\n".join(f"   - {x}" for x in notes) or "   - none"
                sections.append(f"""### {session} - {seq}

1. Load it:
   ```python
   show("{session}", "{seq}")
   ```
2. In the **left view** you see frame 1 (the seed): the red and blue outlines coincide. Check that they sit on the right kidney.
3. In the **right view** (kymograph: head-foot through the kidney, time running left to right), follow the breathing wave. The red and blue outlines should both follow the kidney edge across the whole series.
4. Check these frames (type the command, then look at the left view):
{kf}
5. Step around any frame with `nxt()` / `prv()` (or `nxt(10)`).
6. Write your verdict in `review_sheet.csv`.

Results: mean Dice from frame 2 **{s.get('dice_mean', 'n/a')}** (5th percentile {s.get('dice_p5', 'n/a')}, lowest {s.get('dice_min', 'n/a')} at frame {worst}). Notes:
{nt}
""")
        with open(os.path.join(REVIEW, patient, "review_frames.json"), "w") as f:
            json.dump(frames_json, f, indent=1)
        with open(os.path.join(REVIEW, patient, "per_frame_dice.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["session", "sequence", "frame", "dice", "area_result_px", "area_reference_px", "centroid_distance_mm"])
            w.writeheader()
            for r in per_frame[patient]:
                w.writerow({k: r[k] for k in w.fieldnames})
        lines = "\n".join(
            f"| {r['session']} | {r['sequence']} | {r['dice_mean_f2']} | {r['worst_frame']} | {r['registration_frame0_offset_mm']} | "
            f"{r['motion_image_mm'] or '-'} / {r['motion_registration_mm']} / {r['motion_sam3_mm']} | {r['image_check']} |" for r in table)
        guide = f"""# {patient}: SAM3 vs registration, review guide

Right kidney, 2D dynamic MR. For every sequence you load three files from this folder:
the image, the registration (DIR) mask (**red**) and the SAM3 mask (**blue**). All three are
on the same grid, so nothing needs to be registered or resampled in Slicer.

## Overview

| Session | Sequence | Mean Dice (frames 2+) | Lowest-Dice frame | Reg. frame-0 offset (mm) | Motion image / registration / SAM3 (mm) | Image check |
|---|---|---|---|---|---|---|
{lines}

## Before you start (once per Slicer session)

1. Start **3D Slicer 5.12**.
2. Open the Python console: **View > Python Console** (or `Ctrl+3`).
3. Paste this line and press Enter:
   ```python
   {LOAD_CMD}
   ```
4. Tips: scroll the mouse wheel in a view to step through slices; in the left view one slice = one frame.
   `Ctrl` + scroll zooms, right-drag also zooms, middle-drag pans. Window/level: left-drag in the view.

## Sequences

""" + "\n".join(sections)
        with open(os.path.join(REVIEW, patient, "GUIDE.md"), "w", encoding="utf-8") as f:
            f.write(guide)
        overview.append((patient, sessions, table))
        print(f"  {patient}: {len(table)} sequences")

    with open(os.path.join(REVIEW, "review_sheet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader(); w.writerows(sheet)
    print(f"review_sheet.csv: {len(sheet)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
