"""Export the 2D dynamic image series as compact NIfTIs for visual review.

Reads each dynamic sequence straight from its DICOM folder (non-image objects
skipped) and writes ``<out_dir>/<session>/<sequence>_image.nii.gz`` in the
seg4d dynamic layout (columns x rows x frames) with the header rebuilt from
the DICOM geometry - the same grid as the SAM3 results and the registration
masks, so all three overlay directly in 3D Slicer.

``--bits 8`` (default) stores a display copy: intensities scaled once per
series (0.5th-99.9th percentile -> 0-255), about half the size of the
lossless ``--bits 16`` copy, which keeps the stored DICOM values plus the
scanner's rescale slope/intercept in the header.

Sequences are taken from the registration trajectory file written by
``scripts/image_motion_check.py reg-trajectories`` (keys ``session/sequence``).

Usage::

    python scripts/export_review_images.py --data_root /path/to/data \\
        --sequences reg_trajectories.json --out_dir review_images [--bits 8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seg4d.geometry import dynamic_frame_affine  # noqa: E402
from seg4d.io import parse_2d_dynamic_dicoms  # noqa: E402


def export(dicom_dir: str, out_path: str, bits: int) -> dict:
    frames, geometry = parse_2d_dynamic_dicoms(dicom_dir)
    vol = np.ascontiguousarray(np.stack([ds.pixel_array for _, ds in frames], -1).transpose(1, 0, 2))
    affine = dynamic_frame_affine(geometry)
    if affine is None:
        raise ValueError(f"no usable DICOM geometry in {dicom_dir}")
    if bits == 8:
        lo, hi = np.percentile(vol, [0.5, 99.9])
        data = (np.clip((vol.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
        img = nib.Nifti1Image(data, affine)
    else:
        ds0 = frames[0][1]
        img = nib.Nifti1Image(vol.astype(np.uint16 if vol.min() >= 0 else np.int16), affine)
        img.header.set_slope_inter(float(getattr(ds0, "RescaleSlope", 1.0)), float(getattr(ds0, "RescaleIntercept", 0.0)))
    img.header["descrip"] = f"{os.path.basename(dicom_dir)} {bits}-bit review copy".encode()[:79]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    nib.save(img, out_path)
    return {"frames": len(frames), "shape": list(img.shape), "affine": affine.tolist()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--sequences", required=True, help="JSON with session/sequence keys")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bits", type=int, choices=(8, 16), default=8)
    args = ap.parse_args(argv)
    nib.openers.Opener.default_compresslevel = 9

    keys = sorted(json.load(open(args.sequences)))
    report = {}
    for key in keys:
        session, seq = key.split("/")
        dicom_dir = next((d for d in (os.path.join(args.data_root, session, "dicom", seq),
                                      os.path.join(args.data_root, session, "dicom", seq + "_clean"))
                          if os.path.isdir(d)), None)
        out = os.path.join(args.out_dir, session, f"{seq}_image.nii.gz")
        if dicom_dir is None:
            report[key] = {"error": "no DICOM folder"}; print(f"  {key}: no DICOM folder"); continue
        if os.path.exists(out):
            img = nib.load(out); report[key] = {"frames": img.shape[2], "shape": list(img.shape), "affine": img.affine.tolist(), "existing": True}
            print(f"  {key}: exists, kept"); continue
        try:
            report[key] = export(dicom_dir, out, args.bits)
            print(f"  {key}: {report[key]['frames']} frames, {os.path.getsize(out) / 1e6:.0f} MB", flush=True)
        except Exception as e:  # keep going; report at the end
            report[key] = {"error": f"{type(e).__name__}: {e}"}; print(f"  {key}: ERROR {e}", flush=True)
    with open(os.path.join(args.out_dir, "export_report.json"), "w") as f:
        json.dump(report, f)
    print(f"\n{sum('error' not in v for v in report.values())} of {len(keys)} exported to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
