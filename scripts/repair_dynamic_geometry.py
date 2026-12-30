"""Repair the DICOM geometry of dynamic sequences in conversion_metadata.json.

Some sessions were restructured from dcm2niix output by a script that, when
it could not read the DICOM tags, stored placeholder geometry (position
0,0,0, 1 mm pixels, default orientation). seg4d builds the header of every
dynamic result from this geometry, so such results get a wrong header.

For every dynamic sequence this reads the first image DICOM of
``<data_dir>/dicom/<sequence>`` and, where the metadata disagrees, replaces
ImagePositionPatient, ImageOrientationPatient, PixelSpacing, SliceThickness,
Rows and Columns with the DICOM values. A timestamped backup of the metadata
is written before any change. Image data and results are not touched.

Usage::

    python scripts/repair_dynamic_geometry.py --data_dir /path/to/PN001_MR1_OHNE [--dry_run]
    python scripts/repair_dynamic_geometry.py --data_root /path/to/data [--dry_run]
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time

import numpy as np
import pydicom

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seg4d.io import load_metadata, metadata_path, save_metadata  # noqa: E402


def first_image_header(dicom_dir: str):
    for name in sorted(os.listdir(dicom_dir)):
        path = os.path.join(dicom_dir, name)
        if not os.path.isfile(path) or name.endswith((".7z", ".zip", ".json")):
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:
            continue
        if hasattr(ds, "ImagePositionPatient") and hasattr(ds, "Rows"):
            return ds
    return None


def dicom_geometry(ds) -> dict:
    return {
        "ImagePositionPatient": [float(v) for v in ds.ImagePositionPatient],
        "ImageOrientationPatient": [float(v) for v in ds.ImageOrientationPatient],
        "PixelSpacing": [float(v) for v in ds.PixelSpacing],
        "SliceThickness": float(getattr(ds, "SliceThickness", 0) or 0),
        "Rows": int(ds.Rows),
        "Columns": int(ds.Columns),
    }


def differs(meta_geom: dict, dcm_geom: dict) -> bool:
    for key, tol in (("ImagePositionPatient", 0.01), ("ImageOrientationPatient", 1e-4), ("PixelSpacing", 1e-4)):
        a = meta_geom.get(key)
        if a is None or len(a) != len(dcm_geom[key]) or not np.allclose(a, dcm_geom[key], atol=tol):
            return True
    return False


def repair_session(data_dir: str, dry_run: bool) -> int:
    metadata = load_metadata(data_dir)
    changes = []
    for key, seq in metadata.get("dynamic", {}).items():
        dicom_dir = next((d for d in (os.path.join(data_dir, "dicom", key),
                                      os.path.join(data_dir, "dicom", key + "_clean")) if os.path.isdir(d)), None)
        if dicom_dir is None:
            print(f"  {key}: no DICOM folder, left as is")
            continue
        ds = first_image_header(dicom_dir)
        if ds is None:
            print(f"  {key}: no image DICOM found, left as is")
            continue
        new = dicom_geometry(ds)
        old = seq.get("geometry", {})
        if differs(old, new):
            changes.append(key)
            print(f"  {key}: IPP {old.get('ImagePositionPatient')} -> {new['ImagePositionPatient']}, "
                  f"PS {old.get('PixelSpacing')} -> {new['PixelSpacing']}")
            seq["geometry"] = {**old, **new}
    if changes and not dry_run:
        backup = metadata_path(data_dir) + time.strftime(".bak-%Y%m%d-%H%M%S")
        shutil.copy2(metadata_path(data_dir), backup)
        save_metadata(data_dir, metadata)
        print(f"  repaired {len(changes)} sequence(s); backup {os.path.basename(backup)}")
    return len(changes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data_dir")
    g.add_argument("--data_root", help="Repair every session folder under this root")
    ap.add_argument("--dry_run", action="store_true", help="Only report what would change")
    args = ap.parse_args(argv)

    sessions = [args.data_dir] if args.data_dir else sorted(
        os.path.dirname(os.path.dirname(p)) for p in glob.glob(os.path.join(args.data_root, "*", "nifti", "conversion_metadata.json"))
    )
    total = 0
    for s in sessions:
        print(f"== {os.path.basename(os.path.normpath(s))}")
        total += repair_session(s, args.dry_run)
    print(f"\n{total} sequence(s) {'would be' if args.dry_run else ''} repaired in {len(sessions)} session(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
