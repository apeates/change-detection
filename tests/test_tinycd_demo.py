from io import BytesIO
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest import mock
import urllib.request

import numpy as np
from PIL import Image
import torch

from change_detection.evaluation.metrics import change_counts, metrics_from_counts
from change_detection.data import levir_data
from change_detection.data.levir_data import DEFAULT_DATA_ROOT
from change_detection.data.levir_tiles import TILE_SIZE
from change_detection.inference import tinycd as tinycd_demo
from change_detection.inference.tinycd import (
    ARTIFACTS, CHECKPOINT_NAME, CHECKPOINT_SHA256, LEGACY_CHECKPOINT_NAME,
    LEGACY_CHECKPOINT_SHA256, MAX_SCENE_SIZE, MIN_SCENE_SIZE,
    MODEL_SOURCE_HASHES, SCENE_SIZE, SIAMESE_CHECKPOINT, SIAMESE_SHA256,
    THRESHOLD, UPSTREAM_COMMIT, change_counts_with_ignore, count_regions,
    load_demo_image, load_model, load_multiclass_reference, load_siamese_model,
    metrics_from_counts_with_ignore, pad_for_tiling, predict_probabilities,
    predict_scene, predict_siamese_scene, tile_count_for_shape,
)
from change_detection.visualization.tinycd_demo_images import (
    _layout_comparison_footer, comparison_image, error_legend_caption,
    error_legend_items, error_overlay, mask_png, prediction_overlay,
    probability_heatmap, reference_mask_overlay,
)


APP_PATH = str(Path(__file__).resolve().parent.parent / "apps" / "streamlit" / "streamlit_tinycd.py")
CUSTOM_MANIFEST = Path(__file__).resolve().parent.parent / "custom_scenes.json"
CUSTOM_SCENES_ROOT = Path(__file__).resolve().parent.parent / "artifacts" / "custom_scenes"


def _custom_scenes_ready():
    if not CUSTOM_MANIFEST.is_file():
        return False
    data = json.loads(CUSTOM_MANIFEST.read_text(encoding="utf-8"))
    scenes = data.get("scenes", [])
    if len(scenes) < 4:
        return False
    return all(
        (CUSTOM_SCENES_ROOT / scene["id"] / name).is_file()
        for scene in scenes
        for name in ("t1.png", "t2.png")
    )


def _local_checkpoint_ready():
    checkpoint = ARTIFACTS / CHECKPOINT_NAME
    model_root = ARTIFACTS / f"tinycd-{UPSTREAM_COMMIT}"
    scenes = [
        DEFAULT_DATA_ROOT / "val" / side / sample
        for sample in ("val_56.png", "val_39.png")
        for side in ("A", "B", "label")
    ]
    sources = [model_root / name for name in MODEL_SOURCE_HASHES]
    return checkpoint.is_file() and all(path.is_file() for path in (*sources, *scenes))


def _local_siamese_ready():
    scenes = [
        DEFAULT_DATA_ROOT / "val" / side / sample
        for sample in ("val_56.png", "val_39.png")
        for side in ("A", "B", "label")
    ]
    return SIAMESE_CHECKPOINT.is_file() and all(path.is_file() for path in scenes)


def _streamlit_available():
    deps = ARTIFACTS / "streamlit-deps"
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    try:
        import streamlit  # noqa: F401
        return True
    except ImportError:
        return False


def _streamlit_demo_ready():
    return _local_checkpoint_ready() and _streamlit_available()


def _fmt_int(value):
    return f"{int(value):,}".replace(",", ".")


def _button_by_label(app, label):
    return next(button for button in app.button if button.label == label)


class _TileSignalModel(torch.nn.Module):
    """Return a deterministic probability map derived directly from unnormalized red channel."""

    def forward(self, before, after):
        red = before[:, 0:1] * float(tinycd_demo.STD[0, 0, 0, 0]) + float(tinycd_demo.MEAN[0, 0, 0, 0])
        return red.clamp(0.0, 1.0)


class _NonFiniteModel(torch.nn.Module):
    def __init__(self, fill_value):
        super().__init__()
        self.fill_value = fill_value

    def forward(self, before, after):
        return torch.full((before.shape[0], 1, TILE_SIZE, TILE_SIZE), self.fill_value, dtype=torch.float32)


class _FakeSiameseModel(torch.nn.Module):
    """Map 6-channel [0, 1] tile inputs to signed logits centered at 0.5."""

    def forward(self, inputs):
        # Channel 0 is before-R in [0, 1]; shift by -0.5 so 128/255 > 0 and 127/255 < 0.
        logits = inputs[:, 0:1] - 0.5
        return logits


class TinyCDDemoTests(unittest.TestCase):
    def test_predict_probabilities_stitches_16_tiles_and_threshold_boundary(self):
        before = np.zeros((SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
        after = np.zeros((SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)

        expected = np.empty((SCENE_SIZE, SCENE_SIZE), dtype=np.float32)
        for row in range(4):
            for col in range(4):
                tile_index = row * 4 + col
                value = 10 + tile_index * 15
                y0, y1 = row * TILE_SIZE, (row + 1) * TILE_SIZE
                x0, x1 = col * TILE_SIZE, (col + 1) * TILE_SIZE
                before[y0:y1, x0:x1, 0] = value
                expected[y0:y1, x0:x1] = value / 255.0

        before[0, 0, 0] = 127
        expected[0, 0] = 127 / 255.0
        before[0, 1, 0] = 128
        expected[0, 1] = 128 / 255.0

        model = _TileSignalModel()
        probs = predict_probabilities(model, before, after)
        self.assertEqual(probs.shape, (SCENE_SIZE, SCENE_SIZE))
        self.assertEqual(probs.dtype, np.float32)
        np.testing.assert_allclose(probs, expected, atol=1e-5)

        mask = predict_scene(model, before, after, threshold=THRESHOLD)
        self.assertEqual(mask.shape, (SCENE_SIZE, SCENE_SIZE))
        self.assertEqual(mask.dtype, np.bool_)
        self.assertFalse(bool(mask[0, 0]))
        self.assertTrue(bool(mask[0, 1]))

        class _ExactBoundaryModel(torch.nn.Module):
            def forward(self, a, b):
                out = torch.full((a.shape[0], 1, TILE_SIZE, TILE_SIZE), 0.25, dtype=torch.float32)
                out[:, :, 0, 0] = 0.49
                out[:, :, 0, 1] = 0.50
                out[:, :, 0, 2] = 0.51
                return out

        boundary_mask = predict_scene(_ExactBoundaryModel(), before, after, threshold=0.5)
        self.assertFalse(bool(boundary_mask[0, 0]))
        self.assertFalse(bool(boundary_mask[0, 1]))
        self.assertTrue(bool(boundary_mask[0, 2]))

    def test_predict_probabilities_rejects_bad_shape_dtype_and_non_finite_output(self):
        valid = np.zeros((SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
        wrong_shape = np.zeros((512, 512, 3), dtype=np.uint8)
        wrong_dtype = np.zeros((SCENE_SIZE, SCENE_SIZE, 3), dtype=np.float32)

        model = _TileSignalModel()
        with self.assertRaisesRegex(ValueError, "1024"):
            predict_probabilities(model, wrong_shape, valid)
        with self.assertRaisesRegex(ValueError, "uint8"):
            predict_probabilities(model, valid, wrong_dtype)

        with self.assertRaisesRegex(RuntimeError, "invalid probabilities"):
            predict_probabilities(_NonFiniteModel(float("nan")), valid, valid)
        with self.assertRaisesRegex(RuntimeError, "invalid probabilities"):
            predict_probabilities(_NonFiniteModel(float("inf")), valid, valid)

    def test_predict_siamese_scene_stitches_16_tiles_and_uses_logit_gt_zero(self):
        before = np.zeros((SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
        after = np.zeros((SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
        expected = np.zeros((SCENE_SIZE, SCENE_SIZE), dtype=bool)
        for row in range(4):
            for col in range(4):
                positive = (row + col) % 2 == 0
                y0, y1 = row * TILE_SIZE, (row + 1) * TILE_SIZE
                x0, x1 = col * TILE_SIZE, (col + 1) * TILE_SIZE
                before[y0:y1, x0:x1, 0] = 200 if positive else 50
                expected[y0:y1, x0:x1] = positive

        mask = predict_siamese_scene(_FakeSiameseModel(), before, after)
        self.assertEqual(mask.shape, (SCENE_SIZE, SCENE_SIZE))
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(mask, expected)

        class _ExactZeroLogitModel(torch.nn.Module):
            def forward(self, inputs):
                out = torch.full((inputs.shape[0], 1, TILE_SIZE, TILE_SIZE), -1.0, dtype=torch.float32)
                out[:, :, 0, 0] = -0.01
                out[:, :, 0, 1] = 0.0
                out[:, :, 0, 2] = 0.01
                return out

        boundary = predict_siamese_scene(_ExactZeroLogitModel(), before, after)
        self.assertFalse(bool(boundary[0, 0]))
        self.assertFalse(bool(boundary[0, 1]))
        self.assertTrue(bool(boundary[0, 2]))

        class _BadLogitModel(torch.nn.Module):
            def forward(self, inputs):
                return torch.full((inputs.shape[0], 1, TILE_SIZE, TILE_SIZE), float("nan"))

        with self.assertRaisesRegex(RuntimeError, "invalid logits"):
            predict_siamese_scene(_BadLogitModel(), before, after)

    def test_tile_count_and_reflect_padding_helpers(self):
        self.assertEqual(tile_count_for_shape(1024, 1024), 16)
        self.assertEqual(tile_count_for_shape(300, 410), 4)
        self.assertEqual(tile_count_for_shape(256, 512), 2)
        self.assertEqual(tile_count_for_shape(100, 120), 1)
        self.assertEqual(tile_count_for_shape(MIN_SCENE_SIZE, MIN_SCENE_SIZE), 1)
        self.assertEqual(tile_count_for_shape(MAX_SCENE_SIZE, MAX_SCENE_SIZE), 64)

        with self.assertRaises(ValueError):
            tile_count_for_shape(0, 256)
        with self.assertRaises(ValueError):
            tile_count_for_shape(256, -1)
        with self.assertRaises(ValueError):
            tile_count_for_shape(256, 256, tile_size=0)

        exact = np.zeros((256, 512, 3), dtype=np.uint8)
        self.assertIs(pad_for_tiling(exact), exact)

        for height, width, expected_h, expected_w in (
            (300, 410, 512, 512),
            (100, 120, 256, 256),
            (MIN_SCENE_SIZE, MIN_SCENE_SIZE, 256, 256),
        ):
            rng = np.random.default_rng(height * 1000 + width)
            image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            padded = pad_for_tiling(image)
            expected = np.pad(
                image,
                ((0, expected_h - height), (0, expected_w - width), (0, 0)),
                mode="reflect",
            )
            self.assertEqual(padded.shape, (expected_h, expected_w, 3))
            self.assertEqual(padded.dtype, np.uint8)
            np.testing.assert_array_equal(padded, expected)

    def test_arbitrary_size_reflect_padded_inference_for_tinycd_and_siamese(self):
        class _RecordingTinyCD(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.before_tiles = []
                self.after_tiles = []

            def forward(self, before, after):
                unnorm_b = (before * torch.from_numpy(tinycd_demo.STD) + torch.from_numpy(tinycd_demo.MEAN)) * 255.0
                unnorm_a = (after * torch.from_numpy(tinycd_demo.STD) + torch.from_numpy(tinycd_demo.MEAN)) * 255.0
                self.before_tiles.append(torch.round(unnorm_b).to(torch.uint8).permute(0, 2, 3, 1).numpy())
                self.after_tiles.append(torch.round(unnorm_a).to(torch.uint8).permute(0, 2, 3, 1).numpy())
                red = before[:, 0:1] * float(tinycd_demo.STD[0, 0, 0, 0]) + float(tinycd_demo.MEAN[0, 0, 0, 0])
                return red.clamp(0.0, 1.0)

        class _RecordingSiamese(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.before_tiles = []
                self.after_tiles = []

            def forward(self, inputs):
                self.before_tiles.append(torch.round(inputs[:, :3] * 255.0).to(torch.uint8).permute(0, 2, 3, 1).numpy())
                self.after_tiles.append(torch.round(inputs[:, 3:] * 255.0).to(torch.uint8).permute(0, 2, 3, 1).numpy())
                return inputs[:, 0:1] - 0.5

        def stitch_tiles(tile_batches, height, width):
            tiles = np.concatenate(tile_batches, axis=0)
            rows = (height + (-height) % TILE_SIZE) // TILE_SIZE
            cols = (width + (-width) % TILE_SIZE) // TILE_SIZE
            self.assertEqual(len(tiles), rows * cols)
            canvas = np.empty((rows * TILE_SIZE, cols * TILE_SIZE, 3), dtype=np.uint8)
            for idx, tile in enumerate(tiles):
                r, c = divmod(idx, cols)
                canvas[r * TILE_SIZE:(r + 1) * TILE_SIZE, c * TILE_SIZE:(c + 1) * TILE_SIZE] = tile
            return canvas

        for height, width, expected_tiles in (
            (300, 410, 4),
            (256, 512, 2),
            (100, 120, 1),
            (MIN_SCENE_SIZE, MIN_SCENE_SIZE, 1),
        ):
            with self.subTest(shape=(height, width)):
                self.assertEqual(tile_count_for_shape(height, width), expected_tiles)

                before = np.full((height, width, 3), 20, dtype=np.uint8)
                after = np.full((height, width, 3), 40, dtype=np.uint8)
                # Distinctive non-uniform pattern in green/blue channels to verify reflect padding.
                yy = (np.arange(height, dtype=np.uint8) * 3 % 251)[:, None]
                xx = (np.arange(width, dtype=np.uint8) * 5 % 251)[None, :]
                before[:, :, 1] = yy
                before[:, :, 2] = xx
                after[:, :, 1] = (yy + 17) % 251
                after[:, :, 2] = (xx + 31) % 251

                # Corner signals (in red channel) plus a 5x5 region touching bottom-right edge
                # and a 2x2 sub-threshold region near top-left.
                before[0, 0, 0] = 200  # top-left > 0.5
                before[0, width - 1, 0] = 60  # top-right < 0.5
                before[height - 1, 0, 0] = 90  # bottom-left < 0.5
                before[height - 5:height, width - 5:width, 0] = 220  # 25 px >= 16 px, includes bottom-right corner
                before[10:12, 10:12, 0] = 180  # 4 px < 16 px

                expected_padded_before = np.pad(
                    before,
                    ((0, (-height) % TILE_SIZE), (0, (-width) % TILE_SIZE), (0, 0)),
                    mode="reflect",
                )
                expected_padded_after = np.pad(
                    after,
                    ((0, (-height) % TILE_SIZE), (0, (-width) % TILE_SIZE), (0, 0)),
                    mode="reflect",
                )
                expected_probs = before[:, :, 0].astype(np.float32) / 255.0
                expected_mask = before[:, :, 0] >= 128

                tiny_model = _RecordingTinyCD()
                probs = predict_probabilities(tiny_model, before, after)
                self.assertEqual(probs.shape, (height, width))
                self.assertEqual(probs.dtype, np.float32)
                np.testing.assert_allclose(probs, expected_probs, atol=1e-5)
                self.assertAlmostEqual(float(probs[0, 0]), 200 / 255.0, places=5)
                self.assertAlmostEqual(float(probs[0, width - 1]), 60 / 255.0, places=5)
                self.assertAlmostEqual(float(probs[height - 1, 0]), 90 / 255.0, places=5)
                self.assertAlmostEqual(float(probs[height - 1, width - 1]), 220 / 255.0, places=5)
                np.testing.assert_array_equal(
                    stitch_tiles(tiny_model.before_tiles, height, width),
                    expected_padded_before,
                )
                np.testing.assert_array_equal(
                    stitch_tiles(tiny_model.after_tiles, height, width),
                    expected_padded_after,
                )

                tiny_mask = predict_scene(tiny_model, before, after)
                self.assertEqual(tiny_mask.shape, (height, width))
                self.assertEqual(tiny_mask.dtype, np.bool_)
                np.testing.assert_array_equal(tiny_mask, expected_mask)
                self.assertTrue(bool(tiny_mask[0, 0]))
                self.assertFalse(bool(tiny_mask[0, width - 1]))
                self.assertFalse(bool(tiny_mask[height - 1, 0]))
                self.assertTrue(bool(tiny_mask[height - 1, width - 1]))

                siam_model = _RecordingSiamese()
                siam_mask = predict_siamese_scene(siam_model, before, after)
                self.assertEqual(siam_mask.shape, (height, width))
                self.assertEqual(siam_mask.dtype, np.bool_)
                np.testing.assert_array_equal(siam_mask, expected_mask)
                np.testing.assert_array_equal(
                    stitch_tiles(siam_model.before_tiles, height, width),
                    expected_padded_before,
                )
                np.testing.assert_array_equal(
                    stitch_tiles(siam_model.after_tiles, height, width),
                    expected_padded_after,
                )

                expected_regions = {"count": 1, "total_pixels": 30, "filtered_pixels": 25}
                self.assertEqual(count_regions(tiny_mask, min_pixels=16), expected_regions)
                self.assertEqual(count_regions(siam_mask, min_pixels=16), expected_regions)

                # Verify PNG / overlay / heatmap dimensions on cropped arbitrary-size outputs.
                for mask in (tiny_mask, siam_mask):
                    with Image.open(BytesIO(mask_png(mask))) as decoded:
                        self.assertEqual(decoded.size, (width, height))
                        self.assertEqual(decoded.mode, "L")
                        np.testing.assert_array_equal(np.asarray(decoded) == 255, mask)
                    overlay = prediction_overlay(after, mask, alpha=0.55)
                    self.assertEqual((overlay.size, overlay.mode), ((width, height), "RGB"))

                heatmap = probability_heatmap(after, probs, threshold=THRESHOLD, alpha=0.75)
                self.assertEqual((heatmap.size, heatmap.mode), ((width, height + 104), "RGB"))

    def test_predict_rejects_mismatched_out_of_bounds_non_rgb_and_non_uint8_inputs(self):
        tiny_model = _TileSignalModel()
        siam_model = _FakeSiameseModel()
        cases = (
            ("matching", np.zeros((300, 410, 3), dtype=np.uint8), np.zeros((300, 412, 3), dtype=np.uint8)),
            ("64", np.zeros((63, 128, 3), dtype=np.uint8), np.zeros((63, 128, 3), dtype=np.uint8)),
            ("64", np.zeros((128, 63, 3), dtype=np.uint8), np.zeros((128, 63, 3), dtype=np.uint8)),
            ("2048", np.zeros((2049, 256, 3), dtype=np.uint8), np.zeros((2049, 256, 3), dtype=np.uint8)),
            ("2048", np.zeros((256, 2049, 3), dtype=np.uint8), np.zeros((256, 2049, 3), dtype=np.uint8)),
            ("uint8", np.zeros((128, 128, 3), dtype=np.float32), np.zeros((128, 128, 3), dtype=np.float32)),
            ("uint8", np.zeros((128, 128, 3), dtype=np.uint8), np.zeros((128, 128, 3), dtype=np.uint16)),
            ("RGB", np.zeros((128, 128), dtype=np.uint8), np.zeros((128, 128), dtype=np.uint8)),
            ("RGB", np.zeros((128, 128, 4), dtype=np.uint8), np.zeros((128, 128, 4), dtype=np.uint8)),
        )
        for pattern, before, after in cases:
            with self.subTest(pattern=pattern, before_shape=before.shape, after_shape=after.shape,
                              dtypes=(str(before.dtype), str(after.dtype))):
                with self.assertRaisesRegex(ValueError, pattern):
                    predict_probabilities(tiny_model, before, after)
                with self.assertRaisesRegex(ValueError, pattern):
                    predict_siamese_scene(siam_model, before, after)

    def test_load_siamese_model_missing_and_hash_mismatch_without_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.pt"
            with self.assertRaises(FileNotFoundError):
                load_siamese_model(missing)

            corrupt = Path(folder) / "corrupt.pt"
            corrupt.write_bytes(b"not-a-valid-siamese-checkpoint")
            with mock.patch("change_detection.inference.siamese.load_unet_model") as loader:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_siamese_model(corrupt)
                loader.assert_not_called()

    def test_default_tinycd_checkpoint_identity_rejects_corrupt_and_legacy_weights(self):
        self.assertEqual(CHECKPOINT_NAME, "epoch_40-485be246.pt")
        self.assertEqual(
            CHECKPOINT_SHA256,
            "d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b",
        )
        self.assertNotEqual(CHECKPOINT_NAME, LEGACY_CHECKPOINT_NAME)
        self.assertNotEqual(CHECKPOINT_SHA256, LEGACY_CHECKPOINT_SHA256)

        with tempfile.TemporaryDirectory() as folder:
            corrupt = Path(folder) / "corrupt_tinycd.pt"
            corrupt.write_bytes(b"corrupt-tinycd-checkpoint")
            with mock.patch("torch.load") as loader:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_model(corrupt)
                loader.assert_not_called()

        legacy_path = ARTIFACTS / LEGACY_CHECKPOINT_NAME
        if legacy_path.is_file():
            with mock.patch("torch.load") as loader:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_model(legacy_path)
                loader.assert_not_called()

    def test_multiclass_reference_metrics_union_1_and_2_exclude_255_and_guard_partial(self):
        # 4x4 label grid:
        # row 0: [1, 1, 2, 2]  (change = 4 px: 2 lost + 2 new)
        # row 1: [0, 0, 0, 0]  (unchanged = 4 px)
        # row 2: [255, 255, 255, 255] (excluded = 4 px)
        # row 3: [0, 0, 0, 0]  (unchanged = 4 px)
        labels = np.zeros((4, 4), dtype=np.uint8)
        labels[0, 0:2] = 1
        labels[0, 2:4] = 2
        labels[2, :] = 255

        pred = np.zeros((4, 4), dtype=bool)
        pred[0, 0] = True     # TP on lost (1)
        pred[0, 2:4] = True   # TP on new (2) -> must NOT count as FP
        pred[1, 0] = True     # FP on unchanged (0)
        pred[2, 0:3] = True   # Inside 255 -> must be completely excluded!

        counts = change_counts_with_ignore(pred, labels, full_coverage=True)
        self.assertEqual(counts["tp"], 3)
        self.assertEqual(counts["fp"], 1)
        self.assertEqual(counts["fn"], 1)
        self.assertEqual(counts["lost_hits"], 1)
        self.assertEqual(counts["lost_pixels"], 2)
        self.assertEqual(counts["new_hits"], 2)
        self.assertEqual(counts["new_pixels"], 2)
        self.assertEqual(counts["excluded_pixels"], 4)
        self.assertEqual(counts["valid_pixels"], 12)

        metrics = metrics_from_counts_with_ignore(counts)
        self.assertAlmostEqual(metrics["Precision"], 3 / 4, places=6)
        self.assertAlmostEqual(metrics["Recall"], 3 / 4, places=6)
        self.assertAlmostEqual(metrics["F1"], 3 / 4, places=6)
        self.assertAlmostEqual(metrics["IoU"], 3 / 5, places=6)
        self.assertAlmostEqual(metrics["lost_recall"], 0.5, places=6)
        self.assertAlmostEqual(metrics["new_recall"], 1.0, places=6)

        # Partial reference guard: unlabeled 0 pixels must NOT produce FP/Precision/F1/IoU
        partial_counts = change_counts_with_ignore(pred, labels, full_coverage=False)
        self.assertIsNone(partial_counts["fp"])
        self.assertEqual(partial_counts["tp"], 3)
        self.assertEqual(partial_counts["fn"], 1)
        partial_metrics = metrics_from_counts_with_ignore(partial_counts)
        self.assertIsNone(partial_metrics["Precision"])
        self.assertIsNone(partial_metrics["F1"])
        self.assertIsNone(partial_metrics["IoU"])
        self.assertAlmostEqual(partial_metrics["Recall"], 0.75, places=6)

        # Empty prediction on non-empty labels -> Precision is None (no division by zero), F1 = 0
        empty_counts = change_counts_with_ignore(np.zeros((4, 4), dtype=bool), labels, full_coverage=True)
        empty_metrics = metrics_from_counts_with_ignore(empty_counts)
        self.assertIsNone(empty_metrics["Precision"])
        self.assertEqual(empty_metrics["Recall"], 0.0)
        self.assertEqual(empty_metrics["F1"], 0.0)

        # Zero-change scene -> Recall is None (0/0), FP still counted cleanly; when pred is also empty, all ratios are None
        zero_labels = np.zeros((4, 4), dtype=np.uint8)
        zero_labels[2, :] = 255
        zero_counts = change_counts_with_ignore(pred, zero_labels, full_coverage=True)
        self.assertEqual(zero_counts["fp"], 4)
        zero_metrics = metrics_from_counts_with_ignore(zero_counts)
        self.assertIsNone(zero_metrics["Recall"])
        self.assertEqual(zero_metrics["F1"], 0.0)
        self.assertEqual(zero_metrics["IoU"], 0.0)
        perfect_zero_metrics = metrics_from_counts_with_ignore(
            change_counts_with_ignore(np.zeros((4, 4), dtype=bool), zero_labels, full_coverage=True)
        )
        self.assertIsNone(perfect_zero_metrics["Precision"])
        self.assertIsNone(perfect_zero_metrics["Recall"])
        self.assertIsNone(perfect_zero_metrics["F1"])
        self.assertIsNone(perfect_zero_metrics["IoU"])

        # Confirm load_multiclass_reference validates grayscale, shape, SHA-256 and allowed codes
        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "ok.png"
            Image.fromarray(labels, mode="L").save(ok_path)
            from change_detection.scenes import prepare_custom_scenes as pcs
            ok_sha = pcs.sha256_file(ok_path)
            np.testing.assert_array_equal(
                load_multiclass_reference(ok_path, expected_shape=(4, 4), expected_sha256=ok_sha),
                labels,
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_multiclass_reference(ok_path, expected_shape=(4, 4), expected_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                load_multiclass_reference(ok_path, expected_shape=(8, 8))

            bad_path = Path(tmp) / "bad.png"
            Image.fromarray(np.array([[0, 3]], dtype=np.uint8), mode="L").save(bad_path)
            with self.assertRaisesRegex(ValueError, "unexpected reference mask codes"):
                load_multiclass_reference(bad_path)

        # All-255 mask must report all_excluded=True, fp=None, and all ratios None (never "no change")
        all_255 = np.full((4, 4), 255, dtype=np.uint8)
        all_255_counts = change_counts_with_ignore(pred, all_255, full_coverage=True)
        self.assertTrue(all_255_counts["all_excluded"])
        self.assertEqual(all_255_counts["valid_pixels"], 0)
        self.assertIsNone(all_255_counts["fp"])
        all_255_metrics = metrics_from_counts_with_ignore(all_255_counts)
        for key in ("Precision", "Recall", "F1", "IoU", "lost_recall", "new_recall"):
            self.assertIsNone(all_255_metrics[key], key)

    def test_unknown_coverage_never_defaults_to_full_frame_and_comparison_footer_fits(self):
        from change_detection.scenes import stage25b_loss_eval as s25b

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels_root = tmp_path / "labels"
            sid = "unknown_cov_scene"
            sdir = labels_root / sid
            sdir.mkdir(parents=True)
            Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(sdir / "t1.png")
            Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(sdir / "t2.png")
            Image.fromarray(np.zeros((64, 64), dtype=np.uint8), mode="L").save(sdir / "label.png")

            manifest = {
                "scenes": [
                    {
                        "id": sid,
                        "display_name_tr": "Kansas City, Missouri (North Blue Ridge)",
                        "city": "Kansas City",
                        "state": "Missouri",
                        "scenario_bucket": "small_loss",
                        "t1_date": "2016-06-22",
                        "t2_date": "2020-06-07",
                        "source": "USDA NAIP",
                        "license": "Public Domain",
                        "license_url": "https://example.invalid",
                        "target_resolution_m": 0.6,
                        "ground_extent_m": [38.4, 38.4],
                        "width": 64,
                        "height": 64,
                        "crs": "EPSG:26915",
                        "reviewed": False,
                        "demo_catalog": {
                            "included": True,
                            # Intentionally omit reference_coverage -> must become "unknown", never "full_frame"
                        },
                    }
                ]
            }
            mpath = tmp_path / "s25b.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            empty_custom = tmp_path / "custom.json"
            empty_custom.write_text('{"scenes": []}', encoding="utf-8")

            scenes = s25b.load_external_demo_scenes(
                custom_manifest_path=empty_custom,
                custom_root=tmp_path / "custom_out",
                stage25b_manifest_path=mpath,
                labels_root=labels_root,
            )
            self.assertEqual(len(scenes), 1)
            self.assertEqual(scenes[0]["reference_coverage"], "unknown")
            self.assertFalse(scenes[0]["reference_reviewed"])
            self.assertTrue(scenes[0]["reference_file_exists"])
            self.assertEqual(scenes[0]["reference_status"], "reference_package_missing")
            self.assertFalse(scenes[0]["has_reference"])

    def test_trusted_annotation_package_verification_matrix(self):
        import hashlib
        from change_detection.scenes import stage25b_loss_eval as s25b

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels_root = tmp_path / "labels"
            pkg_root = tmp_path / "pkg"
            empty_custom = tmp_path / "custom.json"
            empty_custom.write_text('{"scenes": []}', encoding="utf-8")

            rgb_a = np.full((64, 64, 3), 25, dtype=np.uint8)
            rgb_a[4:24, 4:24, 0] = 220
            rgb_b = np.full((64, 64, 3), 45, dtype=np.uint8)
            good_lbl = np.zeros((64, 64), dtype=np.uint8)
            good_lbl[4:24, 4:24] = 1
            fake_black = np.zeros((64, 64), dtype=np.uint8)
            bad_code = np.zeros((64, 64), dtype=np.uint8)
            bad_code[0, 0] = 7

            def _write_scene(
                sid,
                mask_arr,
                *,
                local_meta_text=None,
                write_pkg=True,
                pkg_scene_id=None,
                pkg_sha_override=None,
                pkg_stac_t1="stac_t1_ok",
                mask_shape_override=None,
            ):
                sdir = labels_root / sid
                sdir.mkdir(parents=True)
                Image.fromarray(rgb_a, mode="RGB").save(sdir / "t1.png")
                Image.fromarray(rgb_b, mode="RGB").save(sdir / "t2.png")
                arr = mask_shape_override if mask_shape_override is not None else mask_arr
                Image.fromarray(arr, mode="L").save(sdir / "label.png")
                real_sha = hashlib.sha256((sdir / "label.png").read_bytes()).hexdigest()
                if local_meta_text is not None:
                    (sdir / "metadata.json").write_text(local_meta_text, encoding="utf-8")
                if write_pkg:
                    pdir = pkg_root / sid
                    pdir.mkdir(parents=True)
                    ann = {
                        "scene_id": pkg_scene_id or sid,
                        "width": 64,
                        "height": 64,
                        "t1_stac_item_id": pkg_stac_t1,
                        "t2_stac_item_id": "stac_t2_ok",
                        "reviewed": False,
                        "demo_usage": {"reference_coverage": "full_frame"},
                        "files": {"label": {"sha256": pkg_sha_override or real_sha}},
                    }
                    (pdir / "annotation.json").write_text(json.dumps(ann), encoding="utf-8")
                return {
                    "id": sid,
                    "display_name_tr": f"Scene {sid}",
                    "city": "Test",
                    "state": "OH",
                    "scenario_bucket": "small_loss",
                    "t1_date": "2019-07-01",
                    "t2_date": "2023-07-01",
                    "t1_stac_item_id": "stac_t1_ok",
                    "t2_stac_item_id": "stac_t2_ok",
                    "source": "USDA NAIP",
                    "license": "Public Domain",
                    "license_url": "https://example.invalid",
                    "target_resolution_m": 0.6,
                    "ground_extent_m": [38.4, 38.4],
                    "width": 64,
                    "height": 64,
                    "crs": "EPSG:26916",
                    "reviewed": False,
                    "demo_catalog": {
                        "included": True,
                        "category_tr": "Küçük ölçekli bina kaybı",
                        "reference_coverage": "full_frame",
                    },
                }

            # Precompute good_lbl sha for trusted package entries
            ref_tmp = tmp_path / "good_ref.png"
            Image.fromarray(good_lbl, mode="L").save(ref_tmp)
            good_sha = hashlib.sha256(ref_tmp.read_bytes()).hexdigest()
            fake_tmp = tmp_path / "fake_ref.png"
            Image.fromarray(fake_black, mode="L").save(fake_tmp)
            fake_sha = hashlib.sha256(fake_tmp.read_bytes()).hexdigest()

            entries = [
                _write_scene("ok_pair", good_lbl, local_meta_text=json.dumps({"reviewed": False, "files": {"label": {"sha256": good_sha}}})),
                _write_scene("corrupt_meta_valid_mask", good_lbl, local_meta_text="{corrupt", pkg_sha_override=good_sha),
                _write_scene("corrupt_meta_fake_black", fake_black, local_meta_text="{corrupt", pkg_sha_override=good_sha),
                _write_scene("missing_meta_fake_black", fake_black, local_meta_text=None, pkg_sha_override=good_sha),
                _write_scene("tampered_mask_and_local_meta", fake_black, local_meta_text=json.dumps({"reviewed": False, "files": {"label": {"sha256": fake_sha}}}), pkg_sha_override=good_sha),
                _write_scene("wrong_shape_mask", good_lbl, mask_shape_override=np.zeros((32, 32), dtype=np.uint8)),
                _write_scene("bad_code_mask", bad_code),
                _write_scene("missing_pkg", good_lbl, write_pkg=False),
                _write_scene("wrong_pkg_scene_id", good_lbl, pkg_scene_id="other_scene"),
            ]
            mpath = tmp_path / "manifest.json"
            mpath.write_text(json.dumps({"scenes": entries}), encoding="utf-8")

            scenes = {
                s["id"]: s
                for s in s25b.load_external_demo_scenes(
                    custom_manifest_path=empty_custom,
                    custom_root=tmp_path / "c",
                    stage25b_manifest_path=mpath,
                    labels_root=labels_root,
                    annotation_package_root=pkg_root,
                )
            }
            model = _TileSignalModel()

            def _run(sid):
                sc = scenes[sid]
                return tinycd_demo.build_scene_result(
                    model, "custom", sid, rgb_a, rgb_b,
                    has_reference=sc["reference_expected"],
                    reference_path=sc["reference_path"],
                    reference_expected_sha256=sc["reference_expected_sha256"],
                    multiclass_reference=True,
                    reference_coverage=sc["reference_coverage"],
                    reference_reviewed=sc["reference_reviewed"],
                    reference_status=sc["reference_status"],
                    reference_warning_tr=sc["reference_warning_tr"],
                )

            # 1) Valid pair -> verified, prediction & reference available
            r_ok = _run("ok_pair")
            self.assertEqual(r_ok["reference_status"], "verified")
            self.assertIsNotNone(r_ok["reference"])
            self.assertFalse(r_ok["reference_reviewed"])

            # 2) Corrupt local metadata + valid mask matching trusted package -> verified with warning, reviewed stays False
            r_cm_ok = _run("corrupt_meta_valid_mask")
            self.assertEqual(r_cm_ok["reference_status"], "verified")
            self.assertIsNotNone(r_cm_ok["reference"])
            self.assertFalse(r_cm_ok["reference_reviewed"])
            self.assertIsNotNone(r_cm_ok["reference_warning_tr"])

            # 3-9) Invalid / tampered / mismatched / missing-package cases -> prediction still runs,
            # reference disabled, explicit status code, ZERO local paths leaked in error!
            expected_failures = {
                "corrupt_meta_fake_black": "reference_hash_mismatch",
                "missing_meta_fake_black": "reference_hash_mismatch",
                "tampered_mask_and_local_meta": "reference_metadata_conflict",
                "wrong_shape_mask": "reference_invalid_mask",
                "bad_code_mask": "reference_invalid_mask",
                "missing_pkg": "reference_package_missing",
                "wrong_pkg_scene_id": "reference_package_mismatch",
            }
            for sid, exp_status in expected_failures.items():
                res = _run(sid)
                self.assertEqual(res["prediction"].shape, (64, 64), sid)
                self.assertIsNone(res["reference"], sid)
                self.assertIsNone(res["label_mask"], sid)
                self.assertEqual(res["reference_status"], exp_status, sid)
                self.assertIn(exp_status, res["reference_error"], sid)
                self.assertNotIn(str(tmp_path), res["reference_error"], sid)

            # Confirm all 7 naturally label-free scenes keep reference_status == "none"
            real_catalog = s25b.load_external_demo_scenes()
            natural_no_ref = [s for s in real_catalog if s["catalog_source"] == "custom_scenes"]
            self.assertEqual(len(natural_no_ref), 7)
            for sc in natural_no_ref:
                self.assertEqual(sc["reference_status"], "none")
                self.assertFalse(sc["reference_expected"])
                self.assertFalse(sc["has_reference"])

        # Verify legend hiding and measured-width non-clipping footer layout
        self.assertNotIn("Fazladan işaretlenen", [lbl for lbl, _ in error_legend_items(show_fp=False, has_excluded=False)])
        self.assertNotIn("Turuncu", error_legend_caption(show_fp=False, has_excluded=False))
        self.assertNotIn("255", error_legend_caption(show_fp=True, has_excluded=False))
        self.assertIn("255", error_legend_caption(show_fp=False, has_excluded=True))
        for width in (80, 300, 720, 1024):
            items = error_legend_items(show_fp=True, has_excluded=True)
            lay = _layout_comparison_footer(
                width, "Kansas City, Missouri (North Blue Ridge) · Bina değişimi", items
            )
            self.assertLessEqual(lay["margin"] + lay["title_width"], width - lay["margin"] + 1)
            for row in lay["rows"]:
                for x, _lbl, _col, _tw, _th, iw in row:
                    self.assertLessEqual(x + iw, width - lay["margin"] + 1)

    def test_count_regions_empty_diagonal_and_16px_boundary(self):
        empty = np.zeros((32, 32), dtype=bool)
        self.assertEqual(count_regions(empty, min_pixels=16),
                         {"count": 0, "total_pixels": 0, "filtered_pixels": 0})

        diag = np.zeros((32, 32), dtype=bool)
        diag[0:4, 2:4] = True
        diag[4:8, 4:6] = True
        self.assertEqual(count_regions(diag, min_pixels=16),
                         {"count": 1, "total_pixels": 16, "filtered_pixels": 16})

        boundary = np.zeros((32, 32), dtype=bool)
        boundary[0:3, 0:5] = True
        boundary[10:14, 10:14] = True
        self.assertEqual(count_regions(boundary, min_pixels=16),
                         {"count": 1, "total_pixels": 31, "filtered_pixels": 16})

        below_only = np.zeros((32, 32), dtype=bool)
        below_only[0:3, 0:5] = True
        self.assertEqual(count_regions(below_only, min_pixels=16),
                         {"count": 0, "total_pixels": 15, "filtered_pixels": 0})

    def test_demo_images_formats_sizes_and_dimension_checks(self):
        after = np.full((64, 80, 3), 120, dtype=np.uint8)
        prediction = np.zeros((64, 80), dtype=bool)
        prediction[10:30, 15:40] = True
        reference = np.zeros((64, 80), dtype=bool)
        reference[20:40, 20:50] = True
        probs = np.linspace(0.0, 1.0, 64 * 80, dtype=np.float32).reshape(64, 80)

        raw_mask = mask_png(prediction)
        with Image.open(BytesIO(raw_mask)) as decoded:
            self.assertEqual(decoded.size, (80, 64))
            self.assertEqual(decoded.mode, "L")
            arr = np.asarray(decoded)
            self.assertTrue(set(np.unique(arr)).issubset({0, 255}))
            np.testing.assert_array_equal(arr == 255, prediction)

        overlay = prediction_overlay(after, prediction, alpha=0.55)
        self.assertEqual((overlay.size, overlay.mode), ((80, 64), "RGB"))

        errors = error_overlay(after, prediction, reference, alpha=0.55)
        self.assertEqual((errors.size, errors.mode), ((80, 64), "RGB"))

        comparison = comparison_image(after, prediction, reference, "sample_1", alpha=0.55)
        self.assertEqual((comparison.size, comparison.mode), ((80, 64 + 110), "RGB"))

        heatmap = probability_heatmap(after, probs, threshold=0.5, alpha=0.75)
        self.assertEqual((heatmap.size, heatmap.mode), ((80, 64 + 104), "RGB"))

        label_mask = np.zeros((64, 80), dtype=np.uint8)
        label_mask[10:25, 10:25] = 1
        label_mask[30:45, 30:45] = 2
        label_mask[50:60, 50:60] = 255
        ref_ov = reference_mask_overlay(after, label_mask, alpha=0.55)
        self.assertEqual((ref_ov.size, ref_ov.mode), ((80, 64), "RGB"))
        valid_mask = label_mask != 255
        err_excl = error_overlay(after, prediction, (label_mask == 1) | (label_mask == 2),
                                 alpha=0.55, valid_mask=valid_mask, show_fp=True)
        self.assertEqual((err_excl.size, err_excl.mode), ((80, 64), "RGB"))
        # Partial-coverage overlay (show_fp=False) must leave pure-FP pixels identical to base image
        err_partial = error_overlay(after, prediction, np.zeros((64, 80), dtype=bool),
                                    alpha=0.55, valid_mask=valid_mask, show_fp=False)
        np.testing.assert_array_equal(np.asarray(err_partial)[12, 20], after[12, 20])
        comp_excl = comparison_image(after, prediction, (label_mask == 1) | (label_mask == 2),
                                     "manual_scene", alpha=0.55, valid_mask=valid_mask, show_fp=True)
        self.assertEqual((comp_excl.size, comp_excl.mode), ((80, 64 + 110), "RGB"))

        wrong_ref = np.zeros((64, 64), dtype=bool)
        with self.assertRaises(ValueError):
            error_overlay(after, prediction, wrong_ref)
        with self.assertRaises(ValueError):
            comparison_image(after, prediction, wrong_ref, "sample_1")
        with self.assertRaises(ValueError):
            probability_heatmap(after, np.zeros((32, 32), dtype=np.float32))
        with self.assertRaises(ValueError):
            reference_mask_overlay(after, np.zeros((64, 64), dtype=np.uint8))

    def test_build_scene_result_and_scoring_states_work_without_streamlit(self):
        import hashlib

        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            before = np.full((64, 64, 3), 20, dtype=np.uint8)
            before[0:20, 0:20, 0] = 220
            after = np.full((64, 64, 3), 40, dtype=np.uint8)
            model = _TileSignalModel()

            lbl = np.zeros((64, 64), dtype=np.uint8)
            lbl[0:20, 0:20] = 1
            lbl_path = tmp / "label.png"
            Image.fromarray(lbl, mode="L").save(lbl_path)
            good_sha = hashlib.sha256(lbl_path.read_bytes()).hexdigest()

            res_ok = tinycd_demo.build_scene_result(
                model, "custom", "s1", before, after,
                has_reference=True, reference_path=lbl_path,
                reference_expected_sha256=good_sha,
                multiclass_reference=True, reference_coverage="full_frame",
                reference_reviewed=False, display_title="Test Scene",
            )
            self.assertIsNotNone(res_ok["reference"])
            self.assertTrue(res_ok["full_coverage"])
            counts, _ = tinycd_demo.score_prediction(
                res_ok["prediction"], res_ok["reference"],
                label_mask=res_ok["label_mask"], full_coverage=res_ok["full_coverage"],
            )
            self.assertEqual(
                tinycd_demo.classify_reference_scoring_state(counts, full_coverage=True),
                "has_change",
            )

            res_unk = tinycd_demo.build_scene_result(
                model, "custom", "s2", before, after,
                has_reference=True, reference_path=lbl_path,
                reference_expected_sha256=good_sha,
                multiclass_reference=True, reference_coverage="unknown",
                reference_reviewed=False,
            )
            self.assertFalse(res_unk["full_coverage"])
            counts_u, _ = tinycd_demo.score_prediction(
                res_unk["prediction"], res_unk["reference"],
                label_mask=res_unk["label_mask"], full_coverage=res_unk["full_coverage"],
            )
            self.assertEqual(
                tinycd_demo.classify_reference_scoring_state(counts_u, full_coverage=False),
                "partial_or_unknown",
            )

            res_bad = tinycd_demo.build_scene_result(
                model, "custom", "s3", before, after,
                has_reference=True, reference_path=lbl_path,
                reference_expected_sha256="0" * 64,
                multiclass_reference=True, reference_coverage="full_frame",
            )
            self.assertIsNone(res_bad["reference"])
            self.assertIn("doğrulanamadı", res_bad["reference_error"])
            self.assertEqual(res_bad["prediction"].shape, (64, 64))

    def test_binary_and_manual_scoring_parity_and_state_classification(self):
        # Verify identical counts & metrics between binary LEVIR and manual {0,1,2,255} formats
        # across: (1) normal overlap, (2) empty pred + positive ref, (3) empty pred + empty ref,
        # (4) positive pred + empty ref, (5) partial coverage, (6) all-255 excluded.
        cases = [
            (
                "normal",
                np.array([[1, 0, 1, 0], [0, 0, 0, 0]], dtype=bool),
                np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=bool),
                np.array([[1, 2, 0, 0], [0, 0, 0, 0]], dtype=np.uint8),
                "has_change",
            ),
            (
                "zero_pred_pos_ref",
                np.zeros((2, 4), dtype=bool),
                np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=bool),
                np.array([[1, 2, 0, 0], [0, 0, 0, 0]], dtype=np.uint8),
                "has_change",
            ),
            (
                "zero_pred_zero_ref",
                np.zeros((2, 4), dtype=bool),
                np.zeros((2, 4), dtype=bool),
                np.zeros((2, 4), dtype=np.uint8),
                "no_change",
            ),
            (
                "pos_pred_zero_ref",
                np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=bool),
                np.zeros((2, 4), dtype=bool),
                np.zeros((2, 4), dtype=np.uint8),
                "no_change",
            ),
        ]
        for label, pred, ref_bin, ref_mc, expected_state in cases:
            c_bin, m_bin = tinycd_demo.score_prediction(pred, ref_bin, full_coverage=True)
            c_mc, m_mc = tinycd_demo.score_prediction(pred, ref_bin, label_mask=ref_mc, full_coverage=True)
            for key in ("tp", "fp", "fn", "change_pixels", "valid_pixels", "excluded_pixels", "all_excluded"):
                self.assertEqual(c_bin[key], c_mc[key], f"{label}:{key}")
            for key in ("Precision", "Recall", "F1", "IoU"):
                self.assertEqual(m_bin[key], m_mc[key], f"{label}:{key}")
                if m_bin[key] is not None:
                    self.assertTrue(0.0 <= m_bin[key] <= 1.0, f"{label}:{key}={m_bin[key]}")
            self.assertEqual(tinycd_demo.classify_reference_scoring_state(c_bin), expected_state, label)
            self.assertEqual(tinycd_demo.classify_reference_scoring_state(c_mc), expected_state, label)

        # Explicit check for zero pred + positive ref: Precision is None, Recall/F1/IoU are 0.0
        _, m_z = tinycd_demo.score_prediction(
            np.zeros((2, 4), dtype=bool), np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=bool)
        )
        self.assertIsNone(m_z["Precision"])
        self.assertEqual(m_z["Recall"], 0.0)
        self.assertEqual(m_z["F1"], 0.0)
        self.assertEqual(m_z["IoU"], 0.0)

        # Partial coverage: classify_reference_scoring_state(counts) works WITHOUT extra args!
        pred = np.array([[1, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
        ref_mc = np.array([[1, 1, 0, 0], [0, 0, 0, 255]], dtype=np.uint8)
        c_part, m_part = tinycd_demo.score_prediction(
            pred, (ref_mc == 1) | (ref_mc == 2), label_mask=ref_mc, full_coverage=False
        )
        self.assertIsNone(c_part["fp"])
        self.assertIsNone(m_part["Precision"])
        self.assertIsNone(m_part["F1"])
        self.assertIsNone(m_part["IoU"])
        self.assertAlmostEqual(m_part["Recall"], 0.5)
        self.assertEqual(tinycd_demo.classify_reference_scoring_state(c_part), "partial_or_unknown")

        # All-255 excluded -> state is "all_excluded" (distinct from "no_change")
        all255 = np.full((2, 4), 255, dtype=np.uint8)
        c_excl, m_excl = tinycd_demo.score_prediction(
            pred, np.zeros((2, 4), dtype=bool), label_mask=all255, full_coverage=True
        )
        self.assertEqual(tinycd_demo.classify_reference_scoring_state(c_excl), "all_excluded")
        self.assertTrue(all(v is None for v in m_excl.values()))

        # build_scene_result with multiclass_reference=True never defaults to full_frame or reviewed=True
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            before = np.full((64, 64, 3), 20, dtype=np.uint8)
            after = np.full((64, 64, 3), 40, dtype=np.uint8)
            lbl = np.zeros((64, 64), dtype=np.uint8)
            lbl[0:10, 0:10] = 1
            lbl_path = tmp / "label.png"
            Image.fromarray(lbl, mode="L").save(lbl_path)
            import hashlib
            sha = hashlib.sha256(lbl_path.read_bytes()).hexdigest()
            res_default = tinycd_demo.build_scene_result(
                _TileSignalModel(), "custom", "s_def", before, after,
                has_reference=True, reference_path=lbl_path,
                reference_expected_sha256=sha, multiclass_reference=True,
            )
            self.assertEqual(res_default["reference_coverage"], "unknown")
            self.assertFalse(res_default["full_coverage"])
            self.assertFalse(res_default["reference_reviewed"])

    @unittest.skipUnless(
        _local_checkpoint_ready() and _local_siamese_ready() and _custom_scenes_ready(),
        "Local checkpoints or prepared external scenes not found",
    )
    def test_shared_python_pipeline_val_and_external_scenes_without_ui(self):
        from change_detection.scenes import stage25b_loss_eval as s25b
        from change_detection.visualization.tinycd_demo_images import triptych_comparison_image

        bench = tinycd_demo.load_archived_benchmark()
        self.assertEqual(bench["official_pairs"], 128)
        self.assertEqual(f"{bench['active_model']['official']['metrics']['F1'] * 100:.2f}", "90.42")
        self.assertEqual(f"{bench['active_model']['official']['metrics']['IoU'] * 100:.2f}", "82.51")
        self.assertEqual(f"{bench['legacy_model']['official']['metrics']['F1'] * 100:.2f}", "90.47")

        model, _ = load_model()
        siam_model, _ = load_siamese_model()

        # 1) LEVIR validation scene (val_56)
        split = DEFAULT_DATA_ROOT / "val"
        v_before = load_demo_image(split / "A" / "val_56.png")
        v_after = load_demo_image(split / "B" / "val_56.png")
        v_res = tinycd_demo.build_scene_result(
            model, "val", "val_56.png", v_before, v_after, has_reference=True
        )
        v_methods = {
            m["id"]: m
            for m in tinycd_demo.compute_method_comparison(
                v_res, v_before, v_after, siamese_loader=lambda _p: siam_model
            )
        }
        self.assertEqual(
            {k: v_methods["tinycd"]["counts"][k] for k in ("tp", "fp", "fn")},
            {"tp": 16194, "fp": 1568, "fn": 1612},
        )
        self.assertEqual(
            {k: v_methods["siamese_unet"]["counts"][k] for k in ("tp", "fp", "fn")},
            {"tp": 13696, "fp": 2059, "fn": 4110},
        )

        # 2) Label-free external scene (Irvine) + 3) Labeled external scene (Atlanta)
        by_id = {s["id"]: s for s in s25b.load_external_demo_scenes()}
        for sid, expect_ref in (
            ("irvine_great_park_construction", False),
            ("atlanta_forest_cove_med_loss", True),
        ):
            sc = by_id[sid]
            b_img = load_demo_image(sc["t1_path"])
            a_img = load_demo_image(sc["t2_path"])
            res = tinycd_demo.build_scene_result(
                model,
                "custom",
                sid,
                b_img,
                a_img,
                has_reference=sc["reference_expected"],
                reference_path=sc["reference_path"],
                reference_expected_sha256=sc["reference_expected_sha256"],
                multiclass_reference=sc["reference_expected"],
                reference_coverage=sc["reference_coverage"],
                reference_reviewed=sc["reference_reviewed"],
                reference_status=sc["reference_status"],
                reference_warning_tr=sc["reference_warning_tr"],
                display_title=sc["display_name_tr"],
                before_title=f"Önce ({sc['t1_date']})",
                after_title=f"Sonra ({sc['t2_date']})",
            )
            methods = tinycd_demo.compute_method_comparison(
                res, b_img, a_img, siamese_loader=lambda _p: siam_model
            )
            self.assertEqual([m["id"] for m in methods], ["pixel_diff", "siamese_unet", "tinycd"])
            if expect_ref:
                self.assertEqual(res["reference_status"], "verified")
                self.assertFalse(res["reference_reviewed"])
                self.assertIsNotNone(methods[2]["metrics"]["F1"])
            else:
                self.assertEqual(res["reference_status"], "none")
                self.assertIsNone(methods[2]["metrics"])

            trip = triptych_comparison_image(
                b_img,
                a_img,
                res["prediction"],
                title=res["display_title"],
                before_title=res["before_title"],
                after_title=res["after_title"],
                reference=res["reference"],
                valid_mask=res["valid_mask"],
                show_fp=res["full_coverage"],
            )
            self.assertEqual(trip.mode, "RGB")
            self.assertGreater(trip.size[0], trip.size[1])

    @unittest.skipUnless(_local_checkpoint_ready(),
                         "Local TinyCD checkpoint, pinned model sources, or val scenes not found")
    def test_local_tinycd_matches_recorded_val56_and_val39_counts(self):
        model, metadata = load_model()
        self.assertEqual(metadata["sha256"], CHECKPOINT_SHA256)
        split = DEFAULT_DATA_ROOT / "val"
        expected = {
            "val_56.png": ({"tp": 16194, "fp": 1568, "fn": 1612}, "91.06"),
            "val_39.png": ({"tp": 65798, "fp": 13073, "fn": 27829}, "76.29"),
        }
        for sample, (expected_counts, expected_f1) in expected.items():
            before = load_demo_image(split / "A" / sample)
            after = load_demo_image(split / "B" / sample)
            reference = load_demo_image(split / "label" / sample, "L") >= 128
            counts = change_counts(predict_scene(model, before, after), reference)
            self.assertEqual(counts, expected_counts)
            f1 = metrics_from_counts(**counts)["F1"]
            self.assertEqual(f"{f1 * 100:.2f}", expected_f1)

    @unittest.skipUnless(_local_siamese_ready(),
                         "Local Siamese checkpoint or val scenes not found")
    def test_local_siamese_matches_recorded_val56_and_val39_counts(self):
        model, metadata = load_siamese_model()
        self.assertEqual(metadata["sha256"], SIAMESE_SHA256)
        split = DEFAULT_DATA_ROOT / "val"
        expected = {
            "val_56.png": ({"tp": 13696, "fp": 2059, "fn": 4110}, "81.62"),
            "val_39.png": ({"tp": 57836, "fp": 24666, "fn": 35791}, "65.67"),
        }
        for sample, (expected_counts, expected_f1) in expected.items():
            before = load_demo_image(split / "A" / sample)
            after = load_demo_image(split / "B" / sample)
            reference = load_demo_image(split / "label" / sample, "L") >= 128
            counts = change_counts(predict_siamese_scene(model, before, after), reference)
            self.assertEqual(counts, expected_counts)
            f1 = metrics_from_counts(**counts)["F1"]
            self.assertEqual(f"{f1 * 100:.2f}", expected_f1)

    @unittest.skipUnless(_streamlit_demo_ready() and _local_siamese_ready(),
                         "Streamlit demo dependencies, local checkpoints, or val scenes not found")
    def test_streamlit_apptest_random_scene_and_three_way_comparison(self):
        from streamlit.testing.v1 import AppTest

        with mock.patch.object(
            tinycd_demo, "predict_siamese_scene", wraps=tinycd_demo.predict_siamese_scene
        ) as siamese_spy:
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(len(at.warning), 0, at.warning)
            self.assertEqual(at.selectbox(key="scene_val").value, "val_56.png")
            self.assertFalse(_button_by_label(at, "Rastgele örnek").disabled)

            # Predict val_56: TinyCD runs, Siamese does NOT run yet, and Hata Analizi opens immediately.
            _button_by_label(at, "Değişimi göster").click().run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 0)
            view_control = at.segmented_control(key="view_mode_ref")
            self.assertEqual(
                view_control.options,
                ["Hata Analizi", "Tahmin Katmanı", "Olasılık Haritası", "Yöntem Kıyası"],
            )
            self.assertEqual(view_control.value, "Hata Analizi")
            initial_captions = [item.value for item in at.caption]
            self.assertTrue(
                any(
                    "Doğru (TP): 16.194 px" in text
                    and "Kaçırılan (FN): 1.612 px" in text
                    and "Fazladan (FP): 1.568 px" in text
                    for text in initial_captions
                ),
                initial_captions,
            )
            metrics_by_label = {m.label: (m.value, m.delta) for m in at.metric}
            self.assertEqual(metrics_by_label["Sahne F1"][0], "%91,06")
            self.assertIn("En az 16 piksellik değişim bölgeleri", metrics_by_label)
            self.assertIn("Toplam tahmin alanı:", metrics_by_label["En az 16 piksellik değişim bölgeleri"][1])
            initial_mask_bytes = at.session_state["scene_result"]["mask_png"]

            # Open Yöntem Kıyası: Siamese runs ONCE and shows all 3 panels.
            at.segmented_control(key="view_mode_ref").set_value("Yöntem Kıyası").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 1)
            subheaders = [item.value for item in at.subheader]
            self.assertTrue(any(text.startswith("Piksel Farkı · F1 ") for text in subheaders), subheaders)
            self.assertIn("Siamese U-Net · F1 %81,62", subheaders)
            self.assertIn("TinyCD · F1 %91,06", subheaders)
            captions = [item.value for item in at.caption]
            self.assertTrue(any("LEVIR-CD resmi test F1'i" in text and "%90,42" in text for text in captions), captions)

            # Changing opacity and switching views must keep F1, mask, and Siamese call count fixed.
            at.slider(key="alpha").set_value(0.80).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 1)
            self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%91,06")
            self.assertEqual(at.session_state["scene_result"]["mask_png"], initial_mask_bytes)

            at.segmented_control(key="view_mode_ref").set_value("Hata Analizi").run()
            at.segmented_control(key="view_mode_ref").set_value("Yöntem Kıyası").run()
            self.assertEqual(siamese_spy.call_count, 1)

            # Random validation button selects a different scene and clears old results.
            _button_by_label(at, "Rastgele örnek").click().run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertNotEqual(at.selectbox(key="scene_val").value, "val_56.png")
            self.assertEqual(len(at.metric), 0)
            self.assertNotIn("scene_result", at.session_state)

            # Manual selection of val_39 still works and yields expected TinyCD/Siamese scores.
            at.selectbox(key="scene_val").set_value("val_39.png").run()
            _button_by_label(at, "Değişimi göster").click().run()
            self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%76,29")
            at.segmented_control(key="view_mode_ref").set_value("Yöntem Kıyası").run()
            self.assertEqual(siamese_spy.call_count, 2)
            subheaders = [item.value for item in at.subheader]
            self.assertIn("Siamese U-Net · F1 %65,67", subheaders)
            self.assertIn("TinyCD · F1 %76,29", subheaders)

    @unittest.skipUnless(_streamlit_available(), "Streamlit demo dependencies not found")
    def test_streamlit_apptest_random_button_disabled_in_test_split(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rgb = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
            mask = Image.fromarray(np.zeros((16, 16), dtype=np.uint8))
            for split in ("val", "test"):
                for side in ("A", "B", "label"):
                    (root / split / side).mkdir(parents=True)
                for index in (1, 2):
                    name = f"{split}_{index}.png"
                    rgb.save(root / split / "A" / name)
                    rgb.save(root / split / "B" / name)
                    mask.save(root / split / "label" / name)

            with mock.patch.object(levir_data, "DEFAULT_DATA_ROOT", root):
                at = AppTest.from_file(APP_PATH, default_timeout=30).run()
                self.assertEqual(len(at.exception), 0, at.exception)
                split_control = at.segmented_control(key="split")
                self.assertEqual(split_control.options, ["Doğrulama (64)", "Test (128)", "LEVIR dışı örnekler"])
                self.assertEqual(split_control.value, "val")
                self.assertFalse(_button_by_label(at, "Rastgele örnek").disabled)

                split_control.set_value("test").run()
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual(at.segmented_control(key="split").value, "test")
                self.assertEqual(at.selectbox(key="scene_test").value, "test_1.png")
                self.assertTrue(_button_by_label(at, "Rastgele örnek").disabled)

                at.segmented_control(key="split").set_value("custom").run()
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertEqual(at.segmented_control(key="split").value, "custom")
                self.assertTrue(_button_by_label(at, "Rastgele örnek").disabled)

    @unittest.skipUnless(_streamlit_demo_ready(),
                         "Streamlit demo dependencies, local TinyCD checkpoint, or val scenes not found")
    def test_streamlit_apptest_missing_and_bad_hash_siamese_fallback(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "siamese_missing.pt"
            with mock.patch.object(tinycd_demo, "SIAMESE_CHECKPOINT", missing):
                at = AppTest.from_file(APP_PATH, default_timeout=30).run()
                _button_by_label(at, "Değişimi göster").click().run()
                at.segmented_control(key="view_mode_ref").set_value("Yöntem Kıyası").run()
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertTrue(any(str(missing) in item.value for item in at.info))
                subheaders = [item.value for item in at.subheader]
                self.assertTrue(any(text.startswith("Piksel Farkı") for text in subheaders))
                self.assertIn("TinyCD · F1 %91,06", subheaders)
                self.assertFalse(any(text.startswith("Siamese U-Net") for text in subheaders))

            corrupt = Path(folder) / "siamese_bad.pt"
            corrupt.write_bytes(b"corrupted-checkpoint-bytes")
            with mock.patch.object(tinycd_demo, "SIAMESE_CHECKPOINT", corrupt):
                with mock.patch("change_detection.inference.siamese.load_unet_model") as loader:
                    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
                    _button_by_label(at, "Değişimi göster").click().run()
                    at.segmented_control(key="view_mode_ref").set_value("Yöntem Kıyası").run()
                    self.assertEqual(len(at.exception), 0, at.exception)
                    loader.assert_not_called()
                    self.assertTrue(any("SHA-256" in item.value for item in at.error))
                    subheaders = [item.value for item in at.subheader]
                    self.assertTrue(any(text.startswith("Piksel Farkı") for text in subheaders))
                    self.assertIn("TinyCD · F1 %91,06", subheaders)
                    self.assertFalse(any(text.startswith("Siamese U-Net") for text in subheaders))

    @unittest.skipUnless(_streamlit_demo_ready() and _local_siamese_ready(),
                         "Streamlit demo dependencies, local checkpoints, or val scenes not found")
    def test_streamlit_apptest_empty_reference_shows_false_alarms_for_three_methods(self):
        from streamlit.testing.v1 import AppTest

        real_loader = tinycd_demo.load_demo_image

        def blank_label_loader(path, mode="RGB"):
            if mode == "L":
                return np.zeros((SCENE_SIZE, SCENE_SIZE), dtype=np.uint8)
            return real_loader(path, mode=mode)

        with mock.patch.object(tinycd_demo, "load_demo_image", side_effect=blank_label_loader):
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            _button_by_label(at, "Değişimi göster").click().run()
            at.segmented_control(key="view_mode_ref").set_value("Yöntem Kıyası").run()
            self.assertEqual(len(at.exception), 0, at.exception)

            res = at.session_state["scene_result"]
            expected_base_fp = int(res["baseline_prediction"].sum())
            expected_siam_fp = int(res["siamese_prediction"].sum())
            expected_tiny_fp = int(res["prediction"].sum())
            self.assertGreater(expected_base_fp, 0)
            self.assertEqual(expected_siam_fp, 13696 + 2059)
            self.assertEqual(expected_tiny_fp, 16194 + 1568)

            subheaders = [item.value for item in at.subheader]
            captions = [item.value for item in at.caption]
            for label, expected_fp in (
                ("Piksel Farkı", expected_base_fp),
                ("Siamese U-Net", expected_siam_fp),
                ("TinyCD", expected_tiny_fp),
            ):
                formatted_fp = _fmt_int(expected_fp)
                self.assertIn(f"{label} · Yanlış alarm {formatted_fp} px", subheaders)
                self.assertIn(f"TP 0 · FP {formatted_fp} · FN 0 px", captions)

    @unittest.skipUnless(
        _streamlit_demo_ready() and _local_siamese_ready() and _custom_scenes_ready(),
        "Streamlit demo dependencies, local checkpoints, or prepared external scenes not found",
    )
    def test_streamlit_apptest_external_scenes_label_free_and_mask_download(self):
        from streamlit.testing.v1 import AppTest

        with mock.patch.object(
            tinycd_demo, "predict_siamese_scene", wraps=tinycd_demo.predict_siamese_scene
        ) as siamese_spy:
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            top_captions = [item.value for item in at.caption]
            self.assertTrue(
                any("LEVIR-CD resmi test F1'i" in text and "%90,42" in text for text in top_captions),
                top_captions,
            )

            # Switch to external scenes split: all 16 scenes + category filter must appear.
            at.segmented_control(key="split").set_value("custom").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(len(at.warning), 0, at.warning)
            self.assertTrue(_button_by_label(at, "Rastgele örnek").disabled)
            self.assertEqual(len(at.selectbox(key="scene_custom").options), 16)
            self.assertEqual(
                at.selectbox(key="custom_category").options,
                [
                    "Tüm kategoriler (16)",
                    "Yeni bina yapımı (4)",
                    "Küçük ölçekli bina kaybı (4)",
                    "Orta ve büyük ölçekli yıkım (5)",
                    "Karma değişim (yapım ve yıkım) (2)",
                    "Değişim olmayan kontrol örnekleri (1)",
                ],
            )
            self.assertEqual(at.selectbox(key="scene_custom").value, "irvine_great_park_construction")

            subheaders = [item.value for item in at.subheader]
            self.assertIn("Önce (2016-06-02)", subheaders)
            self.assertIn("Sonra (2020-04-24)", subheaders)
            captions = [item.value for item in at.caption]
            self.assertTrue(any("Irvine, Kaliforniya (Great Park)" in text and "0,6 m/piksel" in text for text in captions), captions)
            self.assertTrue(any("USDA Farm Service Agency (NAIP)" in text and "Public Domain" in text for text in captions), captions)

            # Run label-free inference: Tahmin Katmanı shows Önce vs masked Sonra side by side.
            _button_by_label(at, "Değişimi göster").click().run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 0)

            view_control = at.segmented_control(key="view_mode_noref")
            self.assertEqual(view_control.options, ["Tahmin Katmanı", "Olasılık Haritası", "Yöntem Kıyası"])
            self.assertEqual(view_control.value, "Tahmin Katmanı")
            overlay_subheaders = [item.value for item in at.subheader]
            self.assertEqual(overlay_subheaders.count("Önce (2016-06-02)"), 2, overlay_subheaders)
            self.assertIn("Sonra (2020-04-24) · TinyCD Tahmini", overlay_subheaders)

            metrics_by_label = {m.label: (m.value, m.delta) for m in at.metric}
            self.assertNotIn("Sahne F1", metrics_by_label)
            self.assertNotIn("Precision / Recall", metrics_by_label)
            self.assertEqual(metrics_by_label["Görüntü Boyutu"][0], "720 x 720 px")
            self.assertIn("9 parça", metrics_by_label["Görüntü Boyutu"][1])
            self.assertIn("En az 16 piksellik değişim bölgeleri", metrics_by_label)
            self.assertIn("Toplam tahmin alanı:", metrics_by_label["En az 16 piksellik değişim bölgeleri"][1])
            self.assertIn("9 parça", metrics_by_label["Çıkarım Süresi"][1])

            # Verify downloaded mask PNG matches exact original (720, 720) dimensions and binary format.
            result = at.session_state["scene_result"]
            with Image.open(BytesIO(result["mask_png"])) as decoded:
                self.assertEqual(decoded.size, (720, 720))
                self.assertEqual(decoded.mode, "L")
                arr = np.asarray(decoded)
                self.assertTrue(set(np.unique(arr)).issubset({0, 255}))
                np.testing.assert_array_equal(arr == 255, result["prediction"])

            # Open Olasılık Haritası: Önce vs heatmap Sonra side by side, still no Siamese run.
            at.segmented_control(key="view_mode_noref").set_value("Olasılık Haritası").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 0)
            heat_subheaders = [item.value for item in at.subheader]
            self.assertEqual(heat_subheaders.count("Önce (2016-06-02)"), 2, heat_subheaders)
            self.assertIn("Sonra (2020-04-24) · Olasılık Haritası", heat_subheaders)

            # Open Yöntem Kıyası: lazy Siamese runs once and stays cached on alpha change.
            at.segmented_control(key="view_mode_noref").set_value("Yöntem Kıyası").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 1)
            comp_subheaders = [item.value for item in at.subheader]
            self.assertIn("Piksel Farkı", comp_subheaders)
            self.assertIn("Siamese U-Net", comp_subheaders)
            self.assertIn("TinyCD", comp_subheaders)
            self.assertFalse(any("F1" in text for text in comp_subheaders), comp_subheaders)
            comp_captions = [item.value for item in at.caption]
            self.assertTrue(
                any("LEVIR-CD resmi test F1'i" in text and "%90,42" in text for text in comp_captions),
                comp_captions,
            )

            at.slider(key="alpha").set_value(0.75).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 1)

            # Filter by category to labeled external scene (Atlanta) and test 5 view modes + 255 exclusion.
            at.selectbox(key="custom_category").set_value("Orta ve büyük ölçekli yıkım").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertNotIn("scene_result", at.session_state)
            self.assertEqual(len(at.selectbox(key="scene_custom").options), 5)
            at.selectbox(key="scene_custom").set_value("atlanta_forest_cove_med_loss").run()
            _button_by_label(at, "Değişimi göster").click().run()
            self.assertEqual(len(at.exception), 0, at.exception)
            manual_view = at.segmented_control(key="view_mode_manual_ref")
            self.assertEqual(
                manual_view.options,
                ["Hata Analizi", "Tahmin Katmanı", "Olasılık Haritası", "Referans Maskesi", "Yöntem Kıyası"],
            )
            self.assertEqual(manual_view.value, "Hata Analizi")
            atl_metrics = {m.label: (m.value, m.delta) for m in at.metric}
            self.assertEqual(atl_metrics["Sahne F1 (manuel ref.)"][0], "%84,75")
            self.assertIn("255 hariç 115 px", atl_metrics["Sahne F1 (manuel ref.)"][1])
            atl_mask_before = at.session_state["scene_result"]["mask_png"]
            at.slider(key="alpha").set_value(0.80).run()
            self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1 (manuel ref.)"], "%84,75")
            self.assertEqual(at.session_state["scene_result"]["mask_png"], atl_mask_before)

            # Open Referans Maskesi and verify binary-detector note + 0/1/2/255 explanation.
            at.segmented_control(key="view_mode_manual_ref").set_value("Referans Maskesi").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            ref_mode_caps = [item.value for item in at.caption]
            self.assertTrue(
                any("ikili değişim tespiti yapar" in text and "255" in text for text in ref_mode_caps),
                ref_mode_caps,
            )

            # Reset category filter and switch to non-square label-free scene (Commerce City).
            at.selectbox(key="custom_category").set_value("Tüm kategoriler").run()
            at.selectbox(key="scene_custom").set_value("commerce_city_reunion_construction").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertNotIn("scene_result", at.session_state)
            self.assertEqual(len(at.metric), 0)
            co_subheaders = [item.value for item in at.subheader]
            self.assertIn("Önce (2019-08-03)", co_subheaders)
            self.assertIn("Sonra (2021-07-28)", co_subheaders)
            co_captions = [item.value for item in at.caption]
            self.assertTrue(any("Commerce City, Colorado (Reunion)" in text and "460,8 x 384 m" in text for text in co_captions), co_captions)

            # Switching from custom back to val must still show all 4 view modes with Hata Analizi default.
            at.segmented_control(key="split").set_value("val").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            _button_by_label(at, "Değişimi göster").click().run()
            self.assertEqual(len(at.exception), 0, at.exception)
            ref_view = at.segmented_control(key="view_mode_ref")
            self.assertEqual(
                ref_view.options,
                ["Hata Analizi", "Tahmin Katmanı", "Olasılık Haritası", "Yöntem Kıyası"],
            )
            self.assertEqual(ref_view.value, "Hata Analizi")
            ref_captions = [item.value for item in at.caption]
            self.assertTrue(
                any(
                    "Doğru (TP): 16.194 px" in text
                    and "Kaçırılan (FN): 1.612 px" in text
                    and "Fazladan (FP): 1.568 px" in text
                    for text in ref_captions
                ),
                ref_captions,
            )

    @unittest.skipUnless(
        _streamlit_demo_ready() and _local_siamese_ready() and _custom_scenes_ready(),
        "Streamlit demo dependencies, local checkpoints, or prepared external scenes not found",
    )
    def test_streamlit_apptest_external_scene_offline_no_network_calls(self):
        from streamlit.testing.v1 import AppTest

        with (
            mock.patch.object(
                socket, "create_connection",
                side_effect=AssertionError("Unexpected outbound socket connection"),
            ) as mock_connect,
            mock.patch.object(
                urllib.request, "urlopen",
                side_effect=AssertionError("Unexpected outbound HTTP request"),
            ) as mock_urlopen,
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            at.segmented_control(key="split").set_value("custom").run()
            _button_by_label(at, "Değişimi göster").click().run()
            at.segmented_control(key="view_mode_noref").set_value("Yöntem Kıyası").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            res = at.session_state["scene_result"]
            self.assertEqual(res["prediction"].shape, (720, 720))
            self.assertEqual(res["siamese_prediction"].shape, (720, 720))
            mock_connect.assert_not_called()
            mock_urlopen.assert_not_called()

    @unittest.skipUnless(_streamlit_available(), "Streamlit demo dependencies not found")
    def test_streamlit_apptest_missing_external_scene_shows_prepare_command(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.dict(os.environ, {"CUSTOM_SCENES_ROOT": folder}):
                at = AppTest.from_file(APP_PATH, default_timeout=30).run()
                at.segmented_control(key="split").set_value("custom").run()
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertTrue(
                    any("bulunamadı" in item.value for item in at.warning),
                    [item.value for item in at.warning],
                )
                code_blocks = [item.value for item in at.code]
                self.assertTrue(
                    any("prepare_custom_scenes.py" in text for text in code_blocks),
                    code_blocks,
                )

                _button_by_label(at, "Değişimi göster").click().run()
                self.assertEqual(len(at.exception), 0, at.exception)
                self.assertNotIn("scene_result", at.session_state)

    @unittest.skipUnless(_streamlit_available(), "Streamlit demo dependencies not found")
    def test_streamlit_apptest_corrupt_all255_and_unknown_reference_states(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from change_detection.scenes import external_catalog
        from change_detection.scenes import prepare_custom_scenes as pcs
        from change_detection.scenes import stage25b_loss_eval as s25b

        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            labels_root = tmp / "labels"
            pkg_root = tmp / "pkg"
            empty_custom = tmp / "custom.json"
            empty_custom.write_text('{"scenes": []}', encoding="utf-8")

            rgb_a = np.full((64, 64, 3), 20, dtype=np.uint8)
            rgb_a[0:20, 0:20, 0] = 220
            rgb_b = np.full((64, 64, 3), 40, dtype=np.uint8)

            def _mk_scene(sid, label_arr, *, coverage=None, tamper_sha=False):
                sdir = labels_root / sid
                sdir.mkdir(parents=True)
                Image.fromarray(rgb_a, mode="RGB").save(sdir / "t1.png")
                Image.fromarray(rgb_b, mode="RGB").save(sdir / "t2.png")
                Image.fromarray(label_arr, mode="L").save(sdir / "label.png")
                sha = "0" * 64 if tamper_sha else pcs.sha256_file(sdir / "label.png")
                (sdir / "metadata.json").write_text(
                    json.dumps({"id": sid, "reviewed": False, "files": {"label": {"sha256": sha}}}),
                    encoding="utf-8",
                )
                pdir = pkg_root / sid
                pdir.mkdir(parents=True)
                ann = {
                    "scene_id": sid,
                    "width": 64,
                    "height": 64,
                    "reviewed": False,
                    "files": {"label": {"sha256": sha}},
                }
                if coverage is not None:
                    ann["demo_usage"] = {"reference_coverage": coverage}
                (pdir / "annotation.json").write_text(json.dumps(ann), encoding="utf-8")
                demo_cfg = {"included": True, "role": "visual_demo_with_manual_reference_not_blind_benchmark",
                            "category_tr": "Küçük ölçekli bina kaybı", "blind_benchmark_eligible": False}
                if coverage is not None:
                    demo_cfg["reference_coverage"] = coverage
                return {
                    "id": sid,
                    "display_name_tr": f"Test {sid}",
                    "city": "Test",
                    "state": "OH",
                    "scenario_bucket": "small_loss",
                    "t1_date": "2019-07-01",
                    "t2_date": "2023-07-01",
                    "source": "USDA NAIP",
                    "license": "Public Domain",
                    "license_url": "https://example.invalid",
                    "target_resolution_m": 0.6,
                    "ground_extent_m": [38.4, 38.4],
                    "width": 64,
                    "height": 64,
                    "crs": "EPSG:26916",
                    "reviewed": False,
                    "demo_catalog": demo_cfg,
                }

            lbl_ok = np.zeros((64, 64), dtype=np.uint8)
            lbl_ok[0:20, 0:20] = 1
            lbl_255 = np.full((64, 64), 255, dtype=np.uint8)

            manifest = {
                "scenes": [
                    _mk_scene("corrupt_ref", lbl_ok, coverage="full_frame", tamper_sha=True),
                    _mk_scene("all255_ref", lbl_255, coverage="full_frame", tamper_sha=False),
                    _mk_scene("unknown_cov", lbl_ok, coverage=None, tamper_sha=False),
                ]
            }
            mpath = tmp / "s25b.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            fake_model = _TileSignalModel()
            mock_sha = "a" * 64
            try:
                with (
                    mock.patch.dict(os.environ, {"STAGE25B_LABELS_ROOT": str(labels_root)}),
                    mock.patch.object(pcs, "DEFAULT_MANIFEST_PATH", empty_custom),
                    mock.patch.object(s25b, "DEFAULT_EVAL_MANIFEST", mpath),
                    mock.patch.object(tinycd_demo, "CHECKPOINT_NAME", "mock_corrupt_ref_test.pt"),
                    mock.patch.object(tinycd_demo, "CHECKPOINT_SHA256", mock_sha),
                    mock.patch.object(
                        tinycd_demo,
                        "load_model",
                        return_value=(fake_model, {"epoch": 40, "sha256": mock_sha, "path": "mock"}),
                    ),
                ):
                    orig_loader = external_catalog.load_external_demo_scenes

                    def _fake_load(**_kw):
                        return orig_loader(
                            custom_manifest_path=empty_custom,
                            custom_root=tmp / "c",
                            stage25b_manifest_path=mpath,
                            labels_root=labels_root,
                            annotation_package_root=pkg_root,
                        )

                    with mock.patch.object(external_catalog, "load_external_demo_scenes", side_effect=_fake_load):
                        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
                        at.segmented_control(key="split").set_value("custom").run()

                        # 1) Corrupt reference: prediction still runs, warning shown, no Sahne F1
                        at.selectbox(key="scene_custom").set_value("corrupt_ref").run()
                        _button_by_label(at, "Değişimi göster").click().run()
                        self.assertEqual(len(at.exception), 0, at.exception)
                        self.assertTrue(any("doğrulanamadı" in w.value for w in at.warning), [w.value for w in at.warning])
                        self.assertNotIn("Sahne F1 (manuel ref.)", {m.label for m in at.metric})
                        self.assertEqual(at.session_state["scene_result"]["prediction"].shape, (64, 64))

                        # 2) All-255 reference: NEVER shown as "Değişim yok"
                        at.selectbox(key="scene_custom").set_value("all255_ref").run()
                        _button_by_label(at, "Değişimi göster").click().run()
                        self.assertEqual(len(at.exception), 0, at.exception)
                        metrics_map = {m.label: m.value for m in at.metric}
                        self.assertEqual(metrics_map.get("Referans Durumu"), "Değerlendirilemez")
                        self.assertNotIn("Değişim yok", metrics_map.values())

                        # 3) Unknown coverage: FP/F1 disabled, orange FP hidden from legend caption
                        at.selectbox(key="scene_custom").set_value("unknown_cov").run()
                        _button_by_label(at, "Değişimi göster").click().run()
                        self.assertEqual(len(at.exception), 0, at.exception)
                        metrics_map = {m.label: m.value for m in at.metric}
                        self.assertIn("Etiketli Değişim Recall", metrics_map)
                        self.assertNotIn("Sahne F1 (manuel ref.)", metrics_map)
                        self.assertFalse(any("Turuncu" in c.value for c in at.caption), [c.value for c in at.caption])
            finally:
                st.cache_resource.clear()


if __name__ == "__main__":
    unittest.main()
