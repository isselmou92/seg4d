"""SAM3 backend - Sam3TrackerVideoModel via HuggingFace Transformers.

This is the same tracker that powers the SAM3 web demo. Objects can be
seeded with point prompts (positive/negative clicks, e.g. from
:mod:`seg4d.seeds.interactive`) or with a mask on one frame
(``--seed_mode mask`` / ``reslice``). An organ seeded with a mask gets no
points: the tracker API does not accept both for the same object.
"""

from __future__ import annotations

import glob
import os
from typing import Any

import numpy as np
from PIL import Image

from ..constants import ORGAN_OBJECT_IDS
from .base import SeedSpec, VideoSegmenter, VideoSegments


def _load_jpeg_frames(jpeg_dir: str) -> list[Image.Image]:
    """Load every ``*.jpg`` / ``*.jpeg`` frame in ``jpeg_dir`` as RGB PIL images."""
    frame_paths = sorted(glob.glob(os.path.join(jpeg_dir, "*.jpg")))
    if not frame_paths:
        frame_paths = sorted(glob.glob(os.path.join(jpeg_dir, "*.jpeg")))
    return [Image.open(p).convert("RGB") for p in frame_paths]


class SAM3Segmenter(VideoSegmenter):
    """Wrapper around ``Sam3TrackerVideoModel`` from HuggingFace."""

    name = "sam3"
    supports_box_prompts = False
    supports_point_prompts = True
    supports_mask_prompts = True

    def __init__(
        self,
        hf_model_id: str = "facebook/sam3",
        gpus: list[int] | None = None,
        results_base: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.hf_model_id = hf_model_id
        self.gpus = gpus
        self.results_base = results_base
        self._model = None
        self._processor = None
        self._torch_device = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self, device: str) -> None:
        import torch  # local import keeps CLI startup fast
        from transformers import (  # type: ignore
            Sam3TrackerVideoModel,
            Sam3TrackerVideoProcessor,
        )

        if device == "cuda":
            gpu_id = self.gpus[0] if self.gpus else 0
            self._torch_device = torch.device(f"cuda:{gpu_id}")
        else:
            self._torch_device = torch.device("cpu")

        print(f"  Loading SAM3 Tracker from HuggingFace on {self._torch_device}...")
        self._model = Sam3TrackerVideoModel.from_pretrained(self.hf_model_id).to(
            self._torch_device, dtype=torch.bfloat16
        )
        self._processor = Sam3TrackerVideoProcessor.from_pretrained(self.hf_model_id)
        print("  SAM3 Tracker loaded successfully")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def segment_sequence(
        self,
        seq_name: str,
        seq_meta: dict[str, Any],
        seed: SeedSpec,
    ) -> VideoSegments:
        if self._model is None or self._processor is None:
            raise RuntimeError("SAM3Segmenter.load(...) must be called first.")

        jpeg_dir = seq_meta["jpeg_dir"]
        num_frames = int(seq_meta["num_frames"])

        # Masks win over points for the same organ.
        organ_masks: dict[str, np.ndarray] = {
            organ: np.asarray(m, dtype=bool)
            for organ, m in (seed.organ_masks or {}).items()
            if m is not None and np.asarray(m).any()
        }
        organ_points: dict[str, tuple[list[list[int]], list[list[int]]]] = {}
        for organ_name, (pos_pts, neg_pts) in seed.organ_points.items():
            if organ_name in organ_masks or (not pos_pts and not neg_pts):
                continue
            organ_points[organ_name] = (list(pos_pts), list(neg_pts))

        if not organ_points and not organ_masks:
            print(f"    WARNING: No prompts defined for {seq_name}. Skipping.")
            return {}

        seed_frame = int(seed.seed_frames[0]) if seed.seed_frames else 0
        if seed_frame >= num_frames:
            raise ValueError(f"{seq_name}: seed frame {seed_frame} >= {num_frames} frames")

        for organ_name, mask in organ_masks.items():
            print(f"    {organ_name}: mask seed on frame {seed_frame} ({int(mask.sum())} px)")
        for organ_name, (pos_pts, neg_pts) in organ_points.items():
            print(f"    {organ_name}: {len(pos_pts)} positive, "
                  f"{len(neg_pts)} negative points on frame {seed_frame}")

        print(f"    Loading {num_frames} JPEG frames...")
        video_frames = _load_jpeg_frames(jpeg_dir)
        if not video_frames:
            print(f"    WARNING: No JPEG frames found in {jpeg_dir}. Skipping.")
            return {}
        width, height = video_frames[0].size
        print(f"    Loaded {len(video_frames)} frames ({width}x{height})")
        for organ_name, mask in organ_masks.items():
            if mask.shape != (height, width):
                raise ValueError(
                    f"{seq_name}/{organ_name}: seed mask {mask.shape} does not match "
                    f"frame size {(height, width)} (rows x cols)"
                )

        # Debug previews (only when results_base configured)
        if self.results_base:
            from ..seeds.visualize import visualize_seed_masks, visualize_seed_points

            if organ_points:
                visualize_seed_points(jpeg_dir, seq_name, organ_points, self.results_base)
            if organ_masks:
                visualize_seed_masks(jpeg_dir, seq_name, organ_masks, self.results_base, frame=seed_frame)

        return self._run_tracker(video_frames, organ_points, organ_masks, seed_frame, num_frames)

    # ------------------------------------------------------------------
    # Tracker glue
    # ------------------------------------------------------------------

    def _run_tracker(
        self,
        video_frames: list[Image.Image],
        organ_points: dict[str, tuple[list[list[int]], list[list[int]]]],
        organ_masks: dict[str, np.ndarray],
        seed_frame: int,
        num_frames: int,
    ) -> VideoSegments:
        import torch  # type: ignore

        processor = self._processor
        model = self._model
        device = self._torch_device

        inference_session = processor.init_video_session(
            video=video_frames,
            inference_device=device,
            dtype=torch.bfloat16,
        )

        # The processor refuses masks and points in one call, so add them in
        # two calls and run the model on the seed frame after each.
        if organ_masks:
            mask_obj_ids = [ORGAN_OBJECT_IDS[o] for o in organ_masks]
            print(f"    Adding mask prompts on frame {seed_frame}: {list(organ_masks)}")
            processor.add_inputs_to_inference_session(
                inference_session=inference_session,
                frame_idx=seed_frame,
                obj_ids=mask_obj_ids,
                input_masks=[organ_masks[o] for o in organ_masks],
            )
            _ = model(inference_session=inference_session, frame_idx=seed_frame)

        if organ_points:
            obj_ids: list[int] = []
            all_points: list[list[list[int]]] = []
            all_labels: list[list[int]] = []
            for organ_name, (pos_pts, neg_pts) in organ_points.items():
                obj_ids.append(ORGAN_OBJECT_IDS[organ_name])
                all_points.append(list(pos_pts) + list(neg_pts))
                all_labels.append([1] * len(pos_pts) + [0] * len(neg_pts))
            # Sam3 expects shape: [batch=1][num_objects][num_points][2]
            print(f"    Adding point prompts on frame {seed_frame}: {list(organ_points)}")
            processor.add_inputs_to_inference_session(
                inference_session=inference_session,
                frame_idx=seed_frame,
                obj_ids=obj_ids,
                input_points=[all_points],
                input_labels=[all_labels],
            )
            _ = model(inference_session=inference_session, frame_idx=seed_frame)

        print(f"    Propagating through {num_frames} frames...")
        video_segments: VideoSegments = {}
        frame_count = 0

        for tracker_output in model.propagate_in_video_iterator(inference_session):
            frame_idx = int(tracker_output.frame_idx)
            masks = processor.post_process_masks(
                [tracker_output.pred_masks],
                original_sizes=[[
                    inference_session.video_height,
                    inference_session.video_width,
                ]],
                binarize=True,
            )[0]

            per_obj_masks: dict[int, np.ndarray] = {}
            for i, obj_id in enumerate(inference_session.obj_ids):
                if i < masks.shape[0]:
                    mask = masks[i].cpu().numpy().squeeze().astype(bool)
                    per_obj_masks[int(obj_id)] = mask

            video_segments[frame_idx] = per_obj_masks
            frame_count += 1
            if frame_count % 100 == 0:
                print(f"      Propagated {frame_count}/{num_frames} frames...")

        print(f"    Propagation complete: {frame_count} frames")
        if seed_frame > 0:
            print(f"    NOTE: frames before the seed frame ({seed_frame}) are not tracked.")
        return video_segments
