"""Build per-session mask seeds (``seed_masks.json`` + 2D NIfTIs) for SAM3.

Reads the NIMV reference masks and the mask -> session mapping produced for
this project (``nimv_masks_external_IA/mask_to_session_mapping.csv``) and
writes, for every session, a folder ready to copy into the cluster data dir::

    <out_dir>/<session>/seed_masks.json
    <out_dir>/<session>/seed_masks/<sequence>_<organ>.nii.gz   (frame plane only)

Only the 2D dynamic masks are used (sequence digit 2 = 60 brpm, 3 = FB). The
seed frame is stored on its own (a 2D plane, a few hundred kB) instead of the
whole 750-frame series. Running the script again with another ``--organ``
(e.g. liver masks later) adds that organ to the existing JSON files.

Example::

    python scripts/prepare_seed_masks.py \\
        --mapping nimv_masks_external_IA/mask_to_session_mapping.csv \\
        --masks_dir nimv_masks_external_IA/external_IA \\
        --out_dir seed_masks_upload --organ kidney_right

    # then, per session, copy into the cluster data dir, e.g.
    #   scp -r seed_masks_upload/* muw:ai_segmentation/data/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

import nibabel as nib
import numpy as np

NAME_RE = re.compile(r"nimv_mask_(\d+)_(\d)_(\d)_(\d)_(\d)_\d+_.*\.nii(\.gz)?$")
ORGANS = ("liver", "kidney_right", "kidney_left")


def sequence_key(row: dict[str, str], seq_digit: str, plane_digit: str) -> str:
    """Cluster sequence name for a mask: its DICOM folder (e.g. FB_SAG_nb)."""
    folder = (row.get("dicom_folder") or "").replace("_clean", "")
    if folder and folder != "?":
        return folder
    prefix = {"2": "60", "3": "FB"}[seq_digit]
    plane = {"1": "SAG", "2": "COR"}[plane_digit]
    return f"{prefix}_{plane}_b"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mapping", required=True, help="mask_to_session_mapping.csv")
    ap.add_argument("--masks_dir", required=True, help="Folder with the nimv_mask_*.nii files")
    ap.add_argument("--out_dir", required=True, help="Output folder (one sub-folder per session)")
    ap.add_argument("--organ", default="kidney_right", choices=ORGANS,
                    help="Organ these masks show (default: kidney_right)")
    ap.add_argument("--frame", type=int, default=0, help="Seed frame (default: 0)")
    ap.add_argument("--sessions", nargs="*", default=None, help="Only these sessions (default: all)")
    args = ap.parse_args(argv)

    with open(args.mapping, newline="") as f:
        rows = list(csv.DictReader(f))

    written, skipped = 0, []
    json_cache: dict[str, dict] = {}
    for row in rows:
        m = NAME_RE.match(row["mask_file"])
        if not m:
            skipped.append((row["mask_file"], "name not recognised")); continue
        _pat, _mr, _cond, seq_digit, plane_digit = m.groups()[:5]
        if seq_digit not in ("2", "3"):
            continue  # 4D volume masks are not tracker seeds
        session = row["cluster_session"]
        if args.sessions and session not in args.sessions:
            continue

        src = os.path.join(args.masks_dir, row["mask_file"])
        img = nib.load(src)
        data = np.asanyarray(img.dataobj)
        if data.ndim != 3 or args.frame >= data.shape[2]:
            skipped.append((row["mask_file"], f"unexpected shape {data.shape}")); continue
        plane = (data[:, :, args.frame] > 0).astype(np.uint8)
        if not plane.any():
            skipped.append((row["mask_file"], f"empty on frame {args.frame}")); continue

        key = sequence_key(row, seq_digit, plane_digit)
        sess_dir = os.path.join(args.out_dir, session)
        rel = f"seed_masks/{key}_{args.organ}.nii.gz"
        os.makedirs(os.path.join(sess_dir, "seed_masks"), exist_ok=True)
        out = nib.Nifti1Image(plane, img.affine)
        out.header["descrip"] = f"seed {args.organ} frame {args.frame} from {row['mask_file']}"[:79].encode()
        nib.save(out, os.path.join(sess_dir, *rel.split("/")))

        jpath = os.path.join(sess_dir, "seed_masks.json")
        if jpath not in json_cache:
            json_cache[jpath] = json.load(open(jpath)) if os.path.isfile(jpath) else {}
        json_cache[jpath].setdefault(key, {})[args.organ] = {
            "path": rel,
            "frame": args.frame,
            "source": row["mask_file"],
        }
        written += 1

    for jpath, data in json_cache.items():
        with open(jpath, "w") as f:
            json.dump(data, f, indent=2)

    print(f"Wrote {written} seed masks for {len(json_cache)} sessions into {args.out_dir}")
    for name, why in skipped:
        print(f"  skipped {name}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
