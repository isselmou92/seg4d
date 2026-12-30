"""Mask seeds: ``seed_masks.json`` + per-sequence 2D mask NIfTIs.

Used by ``--seed_mode mask``: a reference segmentation (for example a
deformable-registration mask) of one frame seeds the tracker, so the
tracker output starts in exactly the same space as the reference.

File format (paths relative to the JSON file's folder)::

    {
      "60_COR_b": {
        "kidney_right": {"path": "seed_masks/60_COR_b_kidney_right.nii.gz", "frame": 0},
        "liver":        {"path": "seed_masks/60_COR_b_liver.nii.gz",        "frame": 0}
      },
      "FB_SAG_b": { ... }
    }

Each NIfTI holds either the single seed frame as a 2D ``(columns, rows)``
plane, or the whole ``(columns, rows, frames)`` series, in which case
``frame`` selects the plane. The voxel layout must be the seg4d dynamic
layout (see :mod:`seg4d.geometry.dynamic_grid`): the plane's transpose is the
image the tracker sees. Masks are matched to the tracker frames by voxel
index, not by header, so the plane size must equal the JPEG frame size.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

SEED_MASK_FILENAME = "seed_masks.json"


def load_seed_mask_file(path: str) -> dict[str, dict[str, Any]]:
    """Load ``seed_masks.json``. Returns ``{}`` when the file is missing."""
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_sequence_seed_masks(
    seq_name: str,
    seed_mask_data: dict[str, dict[str, Any]],
    base_dir: str,
    image_shape: tuple[int, int] | None,
) -> tuple[dict[str, np.ndarray], int | None]:
    """Read the seed masks for one sequence.

    Returns ``({organ: bool mask (rows, cols)}, seed_frame)``; the frame is
    ``None`` when the sequence has no mask seeds. Empty masks are dropped.

    Raises
    ------
    ValueError
        If the organs use different seed frames, or a mask's size does not
        match the tracker frames.
    """
    import nibabel as nib

    seq_cfg = seed_mask_data.get(seq_name) or {}
    masks: dict[str, np.ndarray] = {}
    frames: set[int] = set()

    for organ, cfg in seq_cfg.items():
        if not cfg:
            continue
        if isinstance(cfg, str):
            cfg = {"path": cfg}
        path = cfg["path"]
        if not os.path.isabs(path):
            path = os.path.join(base_dir, *path.replace("\\", "/").split("/"))
        frame = int(cfg.get("frame", 0))

        data = np.asanyarray(nib.load(path).dataobj)
        data = np.squeeze(data) if data.ndim > 3 else data
        if data.ndim == 3:
            if frame >= data.shape[2]:
                raise ValueError(f"{seq_name}/{organ}: frame {frame} outside {path} ({data.shape[2]} frames)")
            plane = data[:, :, frame]
        elif data.ndim == 2:
            plane = data
        else:
            raise ValueError(f"{seq_name}/{organ}: expected a 2D or 3D mask, got shape {data.shape}")

        mask = np.asarray(plane).T > 0          # (columns, rows) -> image (rows, columns)
        if image_shape is not None and mask.shape != tuple(image_shape):
            raise ValueError(
                f"{seq_name}/{organ}: seed mask is {mask.shape[0]}x{mask.shape[1]} (rows x cols) "
                f"but the tracker frames are {image_shape[0]}x{image_shape[1]}. "
                "The mask must be on the same grid as this sequence's frames."
            )
        if not mask.any():
            print(f"    WARNING: seed mask for {seq_name}/{organ} is empty; ignored.")
            continue
        masks[organ] = mask
        frames.add(frame)

    if len(frames) > 1:
        raise ValueError(f"{seq_name}: all seed masks of a sequence must use the same frame, got {sorted(frames)}")
    return masks, (frames.pop() if frames else None)
