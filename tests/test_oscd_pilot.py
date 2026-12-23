import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("rasterio") and importlib.util.find_spec("torch"),
                     "OSCD pilot dependencies are optional")
class OSCDPilotTests(unittest.TestCase):
    def test_padded_prediction_returns_original_grid(self):
        import torch
        from change_detection.research.oscd_pilot import score_siamese

        class FirstChannel(torch.nn.Module):
            def forward(self, image):
                return image[:, :1]

        before = np.zeros((257, 261, 3), dtype=np.float32)
        before[-1, -1, 0] = 1
        scores = score_siamese(FirstChannel(), before, before)
        self.assertEqual(scores.shape, (257, 261))
        self.assertAlmostEqual(float(scores[0, 0]), 0.5)
        self.assertAlmostEqual(float(scores[-1, -1]), float(torch.tensor(1.0).sigmoid()))

    def test_reprojected_label_preserves_nodata_and_class_zero(self):
        import rasterio
        from rasterio.transform import from_origin
        from change_detection.research.oscd_pilot import NODATA, read_aligned, write_tif

        grid = dict(crs=rasterio.crs.CRS.from_epsg(32640),
                    transform=from_origin(225000, 2700000, 10, 10), width=3, height=2)
        label = np.array([[0, 1, NODATA], [0, 0, 1]], dtype=np.uint8)
        shifted = {**grid, "transform": from_origin(225010, 2700000, 10, 10)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "label.tif"
            write_tif(path, label, shifted, nodata=NODATA)
            values, valid = read_aligned(path, grid, {}, categorical=True)
        np.testing.assert_array_equal(valid, [[False, True, True], [False, True, True]])
        np.testing.assert_array_equal(values[valid], [0, 1, 0, 0])
