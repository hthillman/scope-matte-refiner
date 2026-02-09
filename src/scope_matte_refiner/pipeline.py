"""Matte Refiner pipeline — ViTMatte alpha matte refinement."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image

from scope.core.pipelines.interface import Pipeline, Requirements

from .schema import MatteRefinerConfig
from .trimap import generate_trimap

if TYPE_CHECKING:
    from scope.core.pipelines.base_schema import BasePipelineConfig

logger = logging.getLogger(__name__)

_MODEL_IDS = {
    "small": "hustvl/vitmatte-small-composition-1k",
    "base": "hustvl/vitmatte-base-composition-1k",
}

# ITU-R BT.601 luma coefficients
_LUMA_R, _LUMA_G, _LUMA_B = 0.299, 0.587, 0.114


class MatteRefinerPipeline(Pipeline):
    """Refines coarse segmentation masks into production-quality alpha mattes.

    Uses ViTMatte via HuggingFace Transformers to turn rough binary masks into
    soft alpha mattes with hair detail and semi-transparency.
    """

    @classmethod
    def get_config_class(cls) -> type[BasePipelineConfig]:
        return MatteRefinerConfig

    def __init__(
        self,
        model_variant: str = "small",
        device: torch.device | None = None,
        **kwargs,
    ):
        from transformers import VitMatteForImageMatting, VitMatteImageProcessor

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model_id = _MODEL_IDS.get(model_variant)
        if model_id is None:
            raise ValueError(
                f"Unknown model_variant '{model_variant}'. "
                f"Expected one of: {list(_MODEL_IDS)}"
            )

        logger.info("Loading ViTMatte model: %s", model_id)
        self.processor = VitMatteImageProcessor.from_pretrained(model_id)
        self.model = VitMatteForImageMatting.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        logger.info("ViTMatte model loaded on %s", self.device)

    def prepare(self, **kwargs) -> Requirements:
        return Requirements(input_size=1)

    def __call__(self, **kwargs) -> dict:
        video = kwargs.get("video")
        if video is None:
            raise ValueError("Input video cannot be None for MatteRefinerPipeline")

        mask_source = kwargs.get("mask_source", "threshold")
        threshold_val = kwargs.get("threshold", 0.5)
        erode_kernel = kwargs.get("erode_kernel", 10)
        dilate_kernel = kwargs.get("dilate_kernel", 20)
        output_mode = kwargs.get("output_mode", "alpha")

        results = []
        for frame_tensor in video:
            # (1, H, W, C) uint8 [0, 255] -> (H, W, C) numpy
            frame_np = frame_tensor.squeeze(0).cpu().numpy()
            if frame_np.dtype != np.uint8:
                if frame_np.max() <= 1.0:
                    frame_np = (frame_np * 255).clip(0, 255).astype(np.uint8)
                else:
                    frame_np = frame_np.clip(0, 255).astype(np.uint8)

            h, w = frame_np.shape[:2]

            # --- Obtain coarse mask and RGB image for ViTMatte ---
            if mask_source == "input_as_mask":
                # Input IS the mask from an upstream preprocessor.
                gray = (
                    frame_np[:, :, 0].astype(np.float32) * _LUMA_R
                    + frame_np[:, :, 1].astype(np.float32) * _LUMA_G
                    + frame_np[:, :, 2].astype(np.float32) * _LUMA_B
                ).astype(np.uint8)
                _, coarse_mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                # No original frame available — construct synthetic RGB
                rgb_image = np.zeros_like(frame_np)
                rgb_image[coarse_mask == 255] = [255, 255, 255]
            else:
                # mask_source == "threshold"
                # Input is the original RGB frame.
                rgb_image = frame_np
                luminance = (
                    frame_np[:, :, 0].astype(np.float32) * _LUMA_R
                    + frame_np[:, :, 1].astype(np.float32) * _LUMA_G
                    + frame_np[:, :, 2].astype(np.float32) * _LUMA_B
                ).astype(np.uint8)
                thresh_uint8 = int(threshold_val * 255)
                _, coarse_mask = cv2.threshold(
                    luminance, thresh_uint8, 255, cv2.THRESH_BINARY
                )

            # --- Generate trimap ---
            trimap = generate_trimap(coarse_mask, erode_kernel, dilate_kernel)

            # --- Run ViTMatte ---
            pil_image = Image.fromarray(rgb_image, mode="RGB")
            pil_trimap = Image.fromarray(trimap, mode="L")

            inputs = self.processor(
                images=pil_image, trimaps=pil_trimap, return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                alpha = self.model(**inputs).alphas  # (1, 1, H_pad, W_pad)

            # Crop padding back to original size
            alpha = alpha[0, 0, :h, :w].clamp(0.0, 1.0)  # (H, W)

            # --- Format output ---
            if output_mode == "composited_green":
                fg = torch.from_numpy(rgb_image).float().to(self.device) / 255.0
                bg = torch.zeros_like(fg)
                bg[:, :, 1] = 1.0  # green
                a = alpha.unsqueeze(-1)  # (H, W, 1)
                result = fg * a + bg * (1.0 - a)
            elif output_mode == "composited_black":
                fg = torch.from_numpy(rgb_image).float().to(self.device) / 255.0
                a = alpha.unsqueeze(-1)
                result = fg * a
            else:
                # "alpha" — grayscale matte as 3-channel
                result = alpha.unsqueeze(-1).expand(-1, -1, 3)

            results.append(result.cpu())

        output = torch.stack(results, dim=0).clamp(0.0, 1.0)  # (T, H, W, 3)
        return {"video": output}
