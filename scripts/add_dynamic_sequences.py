"""Convert individual 2D dynamic sequences and add them to a converted session.

For sessions where a dynamic series is missing from ``conversion_metadata.json``
(failed or skipped conversion), this converts just that series with seg4d's
own converter and adds it under ``metadata["dynamic"][<key>]``. Everything
else in the session (other sequences, results) is left untouched, and a
backup of the metadata file is written first.

The output follows the seg4d dynamic layout (``<key>_frames.nii.gz`` plus a
``<key>_frames_jpg/`` folder), whichever converter produced the session's
other sequences; seg4d reads the grid of every dynamic sequence separately.

Usage::

    python scripts/add_dynamic_sequences.py --data_dir /path/to/PN002_MR1_OHNE \\
        --sequence FB_COR_b

    # folder and metadata key can differ (KEY defaults to FOLDER):
    python scripts/add_dynamic_sequences.py --data_dir /path/to/PN004_MR2_OHNE \\
        --sequence FB_SAG_nb:FB_SAG_nb
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seg4d.io import (  # noqa: E402
    convert_2d_dynamic_to_nifti,
    load_metadata,
    metadata_path,
    parse_2d_dynamic_dicoms,
    save_metadata,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--sequence", action="append", required=True,
                    help="DICOM folder under <data_dir>/dicom, optionally FOLDER:KEY")
    ap.add_argument("--overwrite", action="store_true",
                    help="Replace a sequence that is already in the metadata")
    args = ap.parse_args(argv)

    metadata = load_metadata(args.data_dir)
    dynamic = metadata.setdefault("dynamic", {})

    todo = []
    for spec in args.sequence:
        folder, _, key = spec.partition(":")
        key = key or folder
        if key in dynamic and not args.overwrite:
            print(f"  {key}: already in metadata, skipping (use --overwrite)")
            continue
        dicom_dir = os.path.join(args.data_dir, "dicom", folder)
        if not os.path.isdir(dicom_dir):
            print(f"  {key}: no DICOM folder {dicom_dir}, skipping")
            continue
        todo.append((folder, key, dicom_dir))
    if not todo:
        print("Nothing to do.")
        return 0

    backup = metadata_path(args.data_dir) + time.strftime(".bak-%Y%m%d-%H%M%S")
    shutil.copy2(metadata_path(args.data_dir), backup)
    print(f"  Metadata backup: {backup}")

    for folder, key, dicom_dir in todo:
        print(f"\n[Dynamic] {folder} -> {key}")
        frames, geometry = parse_2d_dynamic_dicoms(dicom_dir)
        out_dir = os.path.join(args.data_dir, "nifti", key)
        nifti_path, jpeg_dir = convert_2d_dynamic_to_nifti(frames, out_dir, key)
        dynamic[key] = {
            "num_frames": len(frames),
            "nifti_path": nifti_path,
            "jpeg_dir": jpeg_dir,
            "geometry": geometry,
            "converted_by": "seg4d scripts/add_dynamic_sequences.py",
        }
        save_metadata(args.data_dir, metadata)   # save after each sequence
        print(f"  {key}: {len(frames)} frames added to metadata")
    return 0


if __name__ == "__main__":
    sys.exit(main())
