"""Trimap generation from coarse binary masks."""

import cv2
import numpy as np


def generate_trimap(
    mask: np.ndarray,
    erode_kernel_size: int = 10,
    dilate_kernel_size: int = 20,
) -> np.ndarray:
    """Generate a trimap from a coarse binary mask.

    The trimap partitions the image into three regions:
    - 0 (black): definite background
    - 128 (gray): unknown / transition region
    - 255 (white): definite foreground

    Args:
        mask: Binary mask, shape (H, W), uint8.
              Values should be 0 (background) or 255 (foreground).
        erode_kernel_size: Erosion kernel size for definite foreground.
        dilate_kernel_size: Dilation kernel size for unknown region boundary.

    Returns:
        Trimap as uint8 array, shape (H, W), values in {0, 128, 255}.
    """
    # Ensure binary
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Erode for definite foreground
    erode_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (erode_kernel_size, erode_kernel_size)
    )
    foreground = cv2.erode(binary, erode_k, iterations=1)

    # Dilate for outer boundary of unknown region
    dilate_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilate_kernel_size, dilate_kernel_size)
    )
    dilated = cv2.dilate(binary, dilate_k, iterations=1)

    # Build trimap: start with unknown, then carve out definite regions
    trimap = np.full_like(mask, 128, dtype=np.uint8)
    trimap[dilated == 0] = 0  # definite background
    trimap[foreground == 255] = 255  # definite foreground

    return trimap
