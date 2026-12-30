"""Grid of the 2D dynamic outputs: one frame = one DICOM image, time on axis 2.

Every dynamic result written by seg4d uses the same voxel layout, whichever
converter produced the input NIfTI:

  * axis 0 = DICOM column index (x), axis 1 = DICOM row index (y),
  * axis 2 = frame index (time), stacked along the slice normal at 1 mm.

The JPEG frames fed to the trackers are images in DICOM pixel order
(rows x columns) for both `seg4d convert` and the dcm2niix restructuring
script, so a tracker mask ``m`` (rows x cols) is stored as ``m.T``.

The affine is built from the DICOM geometry (ImagePositionPatient,
ImageOrientationPatient, PixelSpacing) rather than copied from the input
NIfTI, because some converters store the image data rotated relative to the
header they keep. It equals the affine `seg4d convert` writes for its own
frame NIfTIs.
"""

from __future__ import annotations

import glob
import os
from typing import Any

import numpy as np

_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def is_placeholder_geometry(geometry: dict[str, Any]) -> bool:
    """True for the default geometry some converters write when they found no
    DICOM tags: position (0, 0, 0) with 1 mm pixels. A real scan never has
    its first pixel exactly at the scanner origin with exactly 1 mm spacing.
    """
    try:
        ipp = np.asarray(geometry["ImagePositionPatient"], dtype=np.float64)
        ps = np.asarray(geometry["PixelSpacing"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return True
    return bool(np.allclose(ipp, 0.0) and np.allclose(ps, 1.0))


def dynamic_frame_affine(geometry: dict[str, Any]) -> np.ndarray | None:
    """RAS affine of the seg4d dynamic layout, or ``None`` if tags are missing."""
    try:
        ipp = np.asarray(geometry["ImagePositionPatient"], dtype=np.float64)
        iop = np.asarray(geometry["ImageOrientationPatient"], dtype=np.float64)
        ps = np.asarray(geometry["PixelSpacing"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if ipp.shape != (3,) or iop.shape != (6,) or ps.shape != (2,):
        return None
    if is_placeholder_geometry(geometry):
        return None
    row_dir, col_dir = iop[:3], iop[3:]          # along a row / along a column
    normal = np.cross(row_dir, col_dir)
    lps = np.eye(4)
    lps[:3, 0] = row_dir * ps[1]                 # x: next column
    lps[:3, 1] = col_dir * ps[0]                 # y: next row
    lps[:3, 2] = normal * 1.0                    # time, 1 mm along the normal
    lps[:3, 3] = ipp
    return _LPS_TO_RAS @ lps


def jpeg_frame_size(jpeg_dir: str) -> tuple[int, int] | None:
    """``(height, width)`` of the first JPEG frame, or ``None`` if none exist."""
    from PIL import Image

    frames = sorted(glob.glob(os.path.join(jpeg_dir, "*.jpg"))) or sorted(
        glob.glob(os.path.join(jpeg_dir, "*.jpeg"))
    )
    if not frames:
        return None
    with Image.open(frames[0]) as im:
        width, height = im.size
    return height, width
