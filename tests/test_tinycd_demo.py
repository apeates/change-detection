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

from baseline_diff import change_counts, metrics_from_counts
import levir_data
from levir_data import DEFAULT_DATA_ROOT
from levir_tiles import TILE_SIZE
import tinycd_demo
from tinycd_demo import (
    ARTIFACTS, CHECKPOINT_NAME, CHECKPOINT_SHA256, MAX_SCENE_SIZE,
    MIN_SCENE_SIZE, MODEL_SOURCE_HASHES, SCENE_SIZE, SIAMESE_CHECKPOINT,
    SIAMESE_SHA256, THRESHOLD, UPSTREAM_COMMIT, count_regions,
    load_demo_image, load_model, load_siamese_model, pad_for_tiling,
    predict_probabilities, predict_scene, predict_siamese_scene,
    tile_count_for_shape,
)
from tinycd_demo_images import (
    comparison_image, error_overlay, mask_png, prediction_overlay,
    probability_heatmap,
)


APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_tinycd.py")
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
            with mock.patch("train_unet.load_model") as loader:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_siamese_model(corrupt)
                loader.assert_not_called()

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

        wrong_ref = np.zeros((64, 64), dtype=bool)
        with self.assertRaises(ValueError):
            error_overlay(after, prediction, wrong_ref)
        with self.assertRaises(ValueError):
            comparison_image(after, prediction, wrong_ref, "sample_1")
        with self.assertRaises(ValueError):
            probability_heatmap(after, np.zeros((32, 32), dtype=np.float32))

    @unittest.skipUnless(_local_checkpoint_ready(),
                         "Local TinyCD checkpoint, pinned model sources, or val scenes not found")
    def test_local_tinycd_matches_recorded_val56_and_val39_counts(self):
        model, metadata = load_model()
        self.assertEqual(metadata["sha256"], CHECKPOINT_SHA256)
        split = DEFAULT_DATA_ROOT / "val"
        expected = {
            "val_56.png": ({"tp": 16285, "fp": 1433, "fn": 1521}, "91.68"),
            "val_39.png": ({"tp": 63493, "fp": 10882, "fn": 30134}, "75.59"),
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
                    "Doğru (TP): 16.285 px" in text
                    and "Kaçırılan (FN): 1.521 px" in text
                    and "Fazladan (FP): 1.433 px" in text
                    for text in initial_captions
                ),
                initial_captions,
            )
            metrics_by_label = {m.label: (m.value, m.delta) for m in at.metric}
            self.assertEqual(metrics_by_label["Sahne F1"][0], "%91,68")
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
            self.assertIn("TinyCD · F1 %91,68", subheaders)
            captions = [item.value for item in at.caption]
            self.assertTrue(any("LEVIR-CD resmi test F1'i" in text and "%90,47" in text for text in captions), captions)

            # Changing opacity and switching views must keep F1, mask, and Siamese call count fixed.
            at.slider(key="alpha").set_value(0.80).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 1)
            self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%91,68")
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
            self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%75,59")
            at.segmented_control(key="view_mode_ref").set_value("Yöntem Kıyası").run()
            self.assertEqual(siamese_spy.call_count, 2)
            subheaders = [item.value for item in at.subheader]
            self.assertIn("Siamese U-Net · F1 %65,67", subheaders)
            self.assertIn("TinyCD · F1 %75,59", subheaders)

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
                self.assertIn("TinyCD · F1 %91,68", subheaders)
                self.assertFalse(any(text.startswith("Siamese U-Net") for text in subheaders))

            corrupt = Path(folder) / "siamese_bad.pt"
            corrupt.write_bytes(b"corrupted-checkpoint-bytes")
            with mock.patch.object(tinycd_demo, "SIAMESE_CHECKPOINT", corrupt):
                with mock.patch("train_unet.load_model") as loader:
                    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
                    _button_by_label(at, "Değişimi göster").click().run()
                    at.segmented_control(key="view_mode_ref").set_value("Yöntem Kıyası").run()
                    self.assertEqual(len(at.exception), 0, at.exception)
                    loader.assert_not_called()
                    self.assertTrue(any("SHA-256" in item.value for item in at.error))
                    subheaders = [item.value for item in at.subheader]
                    self.assertTrue(any(text.startswith("Piksel Farkı") for text in subheaders))
                    self.assertIn("TinyCD · F1 %91,68", subheaders)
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
            self.assertEqual(expected_tiny_fp, 16285 + 1433)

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
                any("LEVIR-CD resmi test F1'i" in text and "%90,47" in text for text in top_captions),
                top_captions,
            )

            # Switch to external scenes split.
            at.segmented_control(key="split").set_value("custom").run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(len(at.warning), 0, at.warning)
            self.assertTrue(_button_by_label(at, "Rastgele örnek").disabled)
            self.assertEqual(
                at.selectbox(key="scene_custom").options,
                [
                    "Irvine, Kaliforniya (Great Park)",
                    "Commerce City, Colorado (Reunion)",
                    "Meridian, Idaho (Boise Çevresi)",
                    "South Jordan, Utah (Daybreak)",
                    "Sacramento, Kaliforniya (Twin Rivers)",
                    "South Jordan, Utah (Founders Park)",
                    "Fargo, Kuzey Dakota (River Drive South)",
                ],
            )
            self.assertFalse(
                any("Yeni konut inşaatı" in option for option in at.selectbox(key="scene_custom").options)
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
                any("LEVIR-CD resmi test F1'i" in text and "%90,47" in text for text in comp_captions),
                comp_captions,
            )

            at.slider(key="alpha").set_value(0.75).run()
            self.assertEqual(len(at.exception), 0, at.exception)
            self.assertEqual(siamese_spy.call_count, 1)

            # Switching to the non-square second external scene clears old results and updates dates/metadata.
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
                    "Doğru (TP): 16.285 px" in text
                    and "Kaçırılan (FN): 1.521 px" in text
                    and "Fazladan (FP): 1.433 px" in text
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


if __name__ == "__main__":
    unittest.main()
