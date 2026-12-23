"""Leaf PyTorch+NumPy loader and tiled inference for U-Net and BIT checkpoints.

Never imports matplotlib, training loops, or evaluation plotting code.
"""

from __future__ import annotations

import numpy as np
import torch

from change_detection.constants import TILE_SIZE


def _model_registry():
    try:
        from change_detection.models.bit import BIT
        from change_detection.models.early_fusion_unet import EarlyFusionUNet, UNET_MODELS
    except ModuleNotFoundError:
        from bit import BIT
        from early_fusion_unet import EarlyFusionUNet, UNET_MODELS
    return {**UNET_MODELS, BIT.architecture: BIT}, EarlyFusionUNet.architecture


def load_unet_model(path, device="cpu"):
    """Load a verified U-Net or BIT state_dict checkpoint using weights_only=True."""
    models, default_arch = _model_registry()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture", default_arch)
    if architecture not in models:
        raise ValueError(f"Unknown model architecture in {path}: {architecture}")
    model = models[architecture]()
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def batch_tiles(tiles, batch_size):
    """Group an iterable of tiles into fixed-size lists."""
    batch = []
    for tile in tiles:
        batch.append(tile)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _iter_rgb_pair_tiles(before, after, tile_size=TILE_SIZE):
    if tile_size <= 0:
        raise ValueError("Tile size must be positive.")
    if before.ndim != 3 or before.shape[-1] != 3 or after.shape != before.shape:
        raise ValueError("Both RGB images must have the same height and width.")
    height, width = before.shape[:2]
    if not height or not width or height % tile_size or width % tile_size:
        raise ValueError(f"Image dimensions {width}x{height} must be multiples of {tile_size}.")
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            region = np.s_[y:y + tile_size, x:x + tile_size]
            inputs = np.concatenate((before[region], after[region]), axis=-1)
            inputs = np.ascontiguousarray(inputs.transpose(2, 0, 1), dtype=np.float32)
            inputs /= 255.0
            yield x, y, inputs


@torch.inference_mode()
def predict_tiled_logits(model, before, after, batch_size, device="cpu", *, tile_size=TILE_SIZE):
    """Run non-overlapping tiles through a 6-channel change model and stitch logits."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    tiles = _iter_rgb_pair_tiles(before, after, tile_size=tile_size)
    prediction = np.empty(before.shape[:2], dtype=np.float32)
    for batch in batch_tiles(tiles, batch_size):
        inputs = torch.from_numpy(np.stack([item[2] for item in batch])).to(device)
        logits = model(inputs).cpu().numpy()
        for (x, y, _), scores in zip(batch, logits, strict=True):
            prediction[y:y + tile_size, x:x + tile_size] = scores[0]
    return prediction
