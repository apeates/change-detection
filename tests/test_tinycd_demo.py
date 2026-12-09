from io import BytesIO
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import torch

from baseline_diff import change_counts
from levir_data import DEFAULT_DATA_ROOT
from levir_tiles import TILE_SIZE
import tinycd_demo
from tinycd_demo import (
    ARTIFACTS, CHECKPOINT_NAME, CHECKPOINT_SHA256, MODEL_SOURCE_HASHES,
    SCENE_SIZE, THRESHOLD, UPSTREAM_COMMIT, count_regions, load_demo_image,
    load_model, predict_probabilities, predict_scene,
)
from tinycd_demo_images import (
    comparison_image, error_overlay, mask_png, prediction_overlay,
    probability_heatmap,
)


def _local_checkpoint_ready():
    checkpoint = ARTIFACTS / CHECKPOINT_NAME
    model_root = ARTIFACTS / f"tinycd-{UPSTREAM_COMMIT}"
    val56 = [DEFAULT_DATA_ROOT / "val" / side / "val_56.png" for side in ("A", "B", "label")]
    sources = [model_root / name for name in MODEL_SOURCE_HASHES]
    return checkpoint.is_file() and all(path.is_file() for path in (*sources, *val56))


def _streamlit_demo_ready():
    val39 = [DEFAULT_DATA_ROOT / "val" / side / "val_39.png" for side in ("A", "B", "label")]
    if not (_local_checkpoint_ready() and all(path.is_file() for path in val39)):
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
        # Recover [0, 1] red channel from ImageNet-normalized tensor.
        red = before[:, 0:1] * float(tinycd_demo.STD[0, 0, 0, 0]) + float(tinycd_demo.MEAN[0, 0, 0, 0])
        return red.clamp(0.0, 1.0)


class _NonFiniteModel(torch.nn.Module):
    def __init__(self, fill_value):
        super().__init__()
        self.fill_value = fill_value

    def forward(self, before, after):
        return torch.full((before.shape[0], 1, TILE_SIZE, TILE_SIZE), self.fill_value, dtype=torch.float32)


class TinyCDDemoTests(unittest.TestCase):
    def test_predict_probabilities_stitches_16_tiles_and_threshold_boundary(self):
        before = np.zeros((SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)
        after = np.zeros((SCENE_SIZE, SCENE_SIZE, 3), dtype=np.uint8)

        # Assign a distinct intensity to each of the 16 (256x256) tiles.
        expected = np.empty((SCENE_SIZE, SCENE_SIZE), dtype=np.float32)
        for row in range(4):
            for col in range(4):
                tile_index = row * 4 + col
                value = 10 + tile_index * 15  # 10..235
                y0, y1 = row * TILE_SIZE, (row + 1) * TILE_SIZE
                x0, x1 = col * TILE_SIZE, (col + 1) * TILE_SIZE
                before[y0:y1, x0:x1, 0] = value
                expected[y0:y1, x0:x1] = value / 255.0

        # Place explicit below-threshold, exact-threshold, and above-threshold pixels.
        # 127/255 < 0.5, 128/255 > 0.5; use a dedicated model for exact 0.5 equality check.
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

        # Verify strict > threshold behavior when probability equals 0.5 exactly.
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

    def test_count_regions_empty_diagonal_and_16px_boundary(self):
        empty = np.zeros((32, 32), dtype=bool)
        self.assertEqual(count_regions(empty, min_pixels=16),
                         {"count": 0, "total_pixels": 0, "filtered_pixels": 0})

        # Two 4x2 blocks touching only diagonally at (3,3)-(4,4) -> 16 px single 8-connected region.
        diag = np.zeros((32, 32), dtype=bool)
        diag[0:4, 2:4] = True  # 8 px
        diag[4:8, 4:6] = True  # 8 px, touches diagonally
        self.assertEqual(count_regions(diag, min_pixels=16),
                         {"count": 1, "total_pixels": 16, "filtered_pixels": 16})

        # 15-pixel component stays below threshold; 16-pixel component is counted.
        boundary = np.zeros((32, 32), dtype=bool)
        boundary[0:3, 0:5] = True     # 15 px -> excluded
        boundary[10:14, 10:14] = True  # 16 px -> included
        self.assertEqual(count_regions(boundary, min_pixels=16),
                         {"count": 1, "total_pixels": 31, "filtered_pixels": 16})

        below_only = np.zeros((32, 32), dtype=bool)
        below_only[0:3, 0:5] = True  # 15 px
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
                         "Local TinyCD checkpoint, pinned model sources, or val_56.png not found")
    def test_local_checkpoint_matches_recorded_val56_counts(self):
        model, metadata = load_model()
        self.assertEqual(metadata["sha256"], CHECKPOINT_SHA256)
        split = DEFAULT_DATA_ROOT / "val"
        before = load_demo_image(split / "A" / "val_56.png")
        after = load_demo_image(split / "B" / "val_56.png")
        reference = load_demo_image(split / "label" / "val_56.png", "L") >= 128
        prediction = predict_scene(model, before, after)
        counts = change_counts(prediction, reference)
        self.assertEqual(counts, {"tp": 16285, "fp": 1433, "fn": 1521})

    @unittest.skipUnless(_streamlit_demo_ready(),
                         "Streamlit demo dependencies, local TinyCD checkpoint, or val scenes not found")
    def test_streamlit_apptest_val56_opacity_and_val39_flow(self):
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "streamlit_tinycd.py")
        at = AppTest.from_file(app_path, default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.warning), 0, at.warning)

        # Predict val_56 and check F1 + region card label.
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0, at.exception)
        metrics_by_label = {m.label: (m.value, m.delta) for m in at.metric}
        self.assertEqual(metrics_by_label["Sahne F1"][0], "%91,68")
        self.assertIn("En az 16 piksellik değişim bölgeleri", metrics_by_label)
        self.assertIn("Toplam tahmin alanı:", metrics_by_label["En az 16 piksellik değişim bölgeleri"][1])
        initial_mask_bytes = at.session_state["scene_result"]["mask_png"]

        # Switch to Hata Analizi.
        at.segmented_control(key="view_mode").set_value("Hata Analizi").run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%91,68")

        # Opacity change must not affect F1 or the downloaded binary mask.
        at.slider(key="alpha").set_value(0.80).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%91,68")
        self.assertEqual(at.session_state["scene_result"]["mask_png"], initial_mask_bytes)

        # Switching to val_39 clears previous result; predicting gives F1 %75,59.
        at.selectbox(key="scene_val").set_value("val_39.png").run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.metric), 0)
        self.assertNotIn("scene_result", at.session_state)

        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual({m.label: m.value for m in at.metric}["Sahne F1"], "%75,59")


if __name__ == "__main__":
    unittest.main()
