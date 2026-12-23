"""Verified Siamese U-Net checkpoint loader and tiled CPU inference.

Zero matplotlib, train_unet, or evaluate_unet imports.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from change_detection.constants import (
    BATCH_SIZE,
    MAX_SCENE_SIZE,
    MIN_SCENE_SIZE,
    SIAMESE_SHA256,
    TILE_SIZE,
)
from change_detection.models.unet_inference import load_unet_model, predict_tiled_logits
from change_detection.paths import SIAMESE_CHECKPOINT_PATH


SIAMESE_CHECKPOINT = SIAMESE_CHECKPOINT_PATH


def verify_sha256(stream, path, expected):
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual} (expected {expected})")
    return actual


def validate_image_pair(before, after):
    """Validate two aligned uint8 RGB images within supported scene bounds."""
    for name, image in (("before", before), ("after", after)):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected {name} image to be a uint8 RGB array with shape (H, W, 3).")
        if image.dtype != np.uint8:
            raise ValueError(f"Expected {name} image to have uint8 dtype, got {image.dtype}.")
    if before.shape != after.shape:
        raise ValueError(
            f"Expected two aligned RGB images with matching shapes, got {before.shape} and {after.shape}."
        )
    height, width = before.shape[:2]
    if not (MIN_SCENE_SIZE <= height <= MAX_SCENE_SIZE and MIN_SCENE_SIZE <= width <= MAX_SCENE_SIZE):
        raise ValueError(
            f"Image dimensions ({height}x{width}) must be within "
            f"[{MIN_SCENE_SIZE}, {MAX_SCENE_SIZE}] pixels."
        )
    return height, width


def padded_dimensions(height, width, tile_size=TILE_SIZE):
    """Return (padded_height, padded_width) rounded up to multiples of tile_size."""
    if tile_size <= 0:
        raise ValueError("Tile size must be positive.")
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions ({height}x{width}) must be positive.")
    pad_h = (-height) % tile_size
    pad_w = (-width) % tile_size
    return int(height + pad_h), int(width + pad_w)


def tile_count_for_shape(height, width, tile_size=TILE_SIZE):
    """Return the number of non-overlapping tiles required to cover (height, width)."""
    padded_h, padded_w = padded_dimensions(height, width, tile_size=tile_size)
    return (padded_h // tile_size) * (padded_w // tile_size)


def pad_for_tiling(image, tile_size=TILE_SIZE):
    """Reflect-pad an (H, W, C) array on right and bottom to multiples of tile_size."""
    height, width = image.shape[:2]
    padded_h, padded_w = padded_dimensions(height, width, tile_size=tile_size)
    pad_h = padded_h - height
    pad_w = padded_w - width
    if pad_h == 0 and pad_w == 0:
        return image
    return np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")


def load_siamese_model(checkpoint=None):
    """Verify SHA-256 and load the frozen local Siamese U-Net checkpoint on CPU."""
    path = Path(checkpoint) if checkpoint is not None else SIAMESE_CHECKPOINT
    with path.open("rb") as stream:
        digest = verify_sha256(stream, path, SIAMESE_SHA256)
    model = load_unet_model(path, device="cpu")
    if getattr(model, "architecture", None) != "siamese_unet":
        raise ValueError(f"{path}: expected siamese_unet architecture.")
    model = model.to(device="cpu", dtype=torch.float32).eval()
    return model, {"architecture": model.architecture, "sha256": digest, "path": str(path)}


@torch.inference_mode()
def predict_siamese_scene(model, before, after):
    """Predict an (H, W) boolean mask with Siamese U-Net using logit > 0."""
    height, width = validate_image_pair(before, after)
    padded_before = pad_for_tiling(before)
    padded_after = pad_for_tiling(after)
    padded_shape = padded_before.shape[:2]
    model.eval()
    logits = predict_tiled_logits(model, padded_before, padded_after, BATCH_SIZE, "cpu")
    if logits.shape != padded_shape or not np.isfinite(logits).all():
        raise RuntimeError("Siamese U-Net returned invalid logits.")
    cropped_logits = logits if padded_shape == (height, width) else np.ascontiguousarray(logits[:height, :width])
    return cropped_logits > 0
