from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from baseline_diff import change_counts, metrics_from_counts
from levir_data import DEFAULT_DATA_ROOT
from levir_tiles import TILE_SIZE
import tinycd_demo
from tinycd_demo import (
    ARTIFACTS, CHECKPOINT_NAME, CHECKPOINT_SHA256, MODEL_SOURCE_HASHES,
    SCENE_SIZE, SIAMESE_CHECKPOINT, SIAMESE_SHA256, THRESHOLD, UPSTREAM_COMMIT,
    count_regions, load_demo_image, load_model, load_siamese_model,
    predict_probabilities, predict_scene, predict_siamese_scene,
)
from tinycd_demo_images import (
    comparison_image, error_overlay, mask_png, prediction_overlay,
    probability_heatmap,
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


def _streamlit_demo_ready():
    if not _local_checkpoint_ready():
        return False
    deps = ARTIFACTS / "streamlit-deps"
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    try:
        import streamlit  # noqa: F401
        return True
    except ImportError:
        return False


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
        return inputs[:, 0:1] - 0.5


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

    @unittest.skipUnless(_streamlit_demo_ready(),
                         "Streamlit demo dependencies, local TinyCD checkpoint, or val scenes not found")
    def test_streamlit_apptest_val56_opacity_and_val39_flow(self):
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "streamlit_tinycd.py")
        at = AppTest.from_file(app_path, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.warning), 0, at.warning)

        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0, at.exception)
        metrics_by_label = {m.label: (m.value, m.delta) for m in at.metric}
        self.assertEqual(metrics_by_label["Sahne F1"][0], "%91,68")
        self.assertIn("En az 16 piksellik değişim bölgeleri", metrics_by_label)
        self.assertIn("Toplam tahmin alanı:", metrics_by_label["En az 16 piksellik değişim bölgeleri"][1])
        initial_mask_bytes = at.session_state["scene_result"]["mask_png"]

        at.segmented_control(key="view_mode").set_value("Hata Analizi").run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%91,68")

        at.slider(key="alpha").set_value(0.80).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%91,68")
        self.assertEqual(at.session_state["scene_result"]["mask_png"], initial_mask_bytes)

        at.selectbox(key="scene_val").set_value("val_39.png").run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.metric), 0)
        self.assertNotIn("scene_result", at.session_state)

        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%75,59")


if __name__ == "__main__":
    unittest.main()
