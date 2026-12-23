"""Stdlib-only shared constants for inference, evaluation, and Studio."""

from __future__ import annotations


SCENE_SIZE = 1024
MIN_SCENE_SIZE = 64
MAX_SCENE_SIZE = 2048
TILE_SIZE = 256
BATCH_SIZE = 8

THRESHOLD = 0.5
PIXEL_BASELINE_THRESHOLD = 30
MIN_REGION_PIXELS = 16

OFFICIAL_COUNTS: dict[str, int] = {"train": 445, "val": 64, "test": 128}
DEMO_SCENES: tuple[str, ...] = ("val_56.png", "val_39.png")
TEST_DEMO_SCENES: tuple[str, ...] = ("test_102.png", "test_18.png", "test_108.png")
SENSITIVITY_EXCLUSIONS: frozenset[str] = frozenset(("test_9.png", "test_19.png"))

CHECKPOINT_NAME = "epoch_40-485be246.pt"
CHECKPOINT_SHA256 = "d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b"
LEGACY_CHECKPOINT_NAME = "epoch_40-cae2a604.pt"
LEGACY_CHECKPOINT_SHA256 = "dc5eca2b1ed9fa0a37fdf23993f111b9c6b06e71bb33bbcd1e6d5f3bdf64ba2a"
EPOCH = 40

SIAMESE_SHA256 = "9ea5ebb4ac896b708576f5e6fa169d29ac846f5b0420b421995e1a64ef1df5f9"

UPSTREAM_COMMIT = "1696827ffb7473c448591aaaa4434d4d4934a1ba"
MODEL_SOURCE_HASHES: dict[str, str] = {
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/change_classifier.py": "b9ec63a09859afe48617f4ffcb2a71990b4627bad082e39cc71e24e5ba291eab",
    "models/layers.py": "5fcfef498f68b53e069722d3d98dc6019f44fca2f59dc926d4aeabed9802c7fc",
}

COMPARE_METHOD_IDS: tuple[str, ...] = ("pixel_diff", "siamese_unet", "tinycd")

SEMANTIC_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "prediction": (56, 189, 248),
    "tp": (34, 197, 94),
    "fn": (168, 85, 247),
    "fp": (249, 115, 22),
    "excluded": (245, 158, 11),
    "ref_lost": (239, 68, 68),
    "ref_new": (6, 182, 212),
}
