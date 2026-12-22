"""Tests for Stage 2.5B-2 polygon GeoJSON, lossless rasterization, 6-panel review packs, and gallery."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import stage25b_labeling as s25l
import stage25b_loss_eval as s25b
import tinycd_loss_masks as tlm


def _make_fake_scene_dir(root: Path, sid: str = "demo_scene") -> tuple[Path, dict]:
    scene_dir = root / sid
    scene_dir.mkdir(parents=True, exist_ok=True)
    t1 = np.full((64, 64, 3), 90, dtype=np.uint8)
    t2 = np.full((64, 64, 3), 140, dtype=np.uint8)
    Image.fromarray(t1, mode="RGB").save(scene_dir / "t1.png", format="PNG", compress_level=6)
    Image.fromarray(t2, mode="RGB").save(scene_dir / "t2.png", format="PNG", compress_level=6)
    meta = {
        "id": sid,
        "display_name_tr": "Demo Sehir (Test)",
        "city": "Columbus",
        "state": "Ohio",
        "country": "USA",
        "group": "columbus_demo",
        "scenario_bucket": "mixed_change",
        "source": "USDA NAIP",
        "license": "Public Domain",
        "bbox": [-83.001, 39.960, -83.000, 39.961],
        "utm_bbox": [329000.0, 4425000.0, 329038.4, 4425038.4],
        "crs": "EPSG:26917",
        "t1_date": "2019-07-01",
        "t2_date": "2023-07-01",
        "target_resolution_m": 0.6,
        "width": 64,
        "height": 64,
        "alignment": {"method": "test", "measured_shift_px": {"euclidean_px": 0.31}},
        "reviewer": "pending_human_review",
        "reviewed": False,
        "files": {
            "t1": {"path": f"runs/stage25/labels/{sid}/t1.png"},
            "t2": {"path": f"runs/stage25/labels/{sid}/t2.png"},
        },
    }
    (scene_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return scene_dir, meta


class Stage25BLabelingTests(unittest.TestCase):
    def test_build_validate_and_rasterize_polygons_with_holes_and_255_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, meta = _make_fake_scene_dir(Path(tmp))
            fc = s25l.build_polygons_geojson(
                meta,
                [
                    {
                        "building_id": "L01",
                        "class_code": 1,
                        "rings": [
                            [[4, 4], [24, 4], [24, 24], [4, 24], [4, 4]],
                            [[10, 10], [18, 10], [18, 18], [10, 18], [10, 10]],  # courtyard hole
                        ],
                        "note": "Courtyard building absent in T2",
                    },
                    {
                        "building_id": "N01",
                        "class_code": 2,
                        "rings": [[[34, 34], [54, 34], [54, 54], [34, 54], [34, 34]]],
                        "note": "New structure in T2",
                    },
                    {
                        "building_id": "U01",
                        "class_code": 255,
                        "rings": [[[20, 20], [30, 20], [30, 30], [20, 30], [20, 20]]],
                        "note": "Occluded corner",
                    },
                ],
            )
            mask = s25l.rasterize_polygons(fc, width=64, height=64)
            self.assertEqual(mask.shape, (64, 64))
            self.assertEqual(mask.dtype, np.uint8)
            self.assertEqual(int(mask[6, 6]), 1)     # outer ring of L01
            self.assertEqual(int(mask[14, 14]), 0)   # courtyard hole stays 0
            self.assertEqual(int(mask[44, 44]), 2)   # N01
            self.assertEqual(int(mask[22, 22]), 255) # U01 takes precedence over L01 overlap

            # RFC 7946 §3.1.6 winding: outer WGS84 rings CCW (>0), interior holes CW (<0),
            # and geometry projects back to pixel_rings modulo start rotation/reversal within 0.05 px.
            outer_l01 = fc["features"][0]["geometry"]["coordinates"][0]
            hole_l01 = fc["features"][0]["geometry"]["coordinates"][1]
            self.assertGreater(s25l.ring_signed_area(outer_l01), 0.0)
            self.assertLess(s25l.ring_signed_area(hole_l01), 0.0)
            geom_ring = fc["features"][1]["geometry"]["coordinates"][0]
            self.assertGreater(s25l.ring_signed_area(geom_ring), 0.0)
            back_px = s25l.wgs84_ring_to_pixel(geom_ring, meta["crs"], meta["utm_bbox"], 0.6)
            self.assertLessEqual(
                s25l.ring_equivalence_error([[34, 34], [54, 34], [54, 54], [34, 54], [34, 34]], back_px),
                0.05,
            )
            self.assertEqual(s25l.check_geometry_pixel_ring_consistency(fc), [])

    def test_validator_rejects_duplicate_ids_and_unmasked_class1_class2_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, meta = _make_fake_scene_dir(Path(tmp))
            with self.assertRaisesRegex(ValueError, "duplicate building_id"):
                s25l.build_polygons_geojson(
                    meta,
                    [
                        {"building_id": "L01", "class_code": 1, "rings": [[[2, 2], [10, 2], [10, 10], [2, 10]]]},
                        {"building_id": "L01", "class_code": 1, "rings": [[[20, 20], [30, 20], [30, 30], [20, 30]]]},
                    ],
                )

            with self.assertRaisesRegex(ValueError, "Unresolved class 1 / class 2 overlap"):
                s25l.build_polygons_geojson(
                    meta,
                    [
                        {"building_id": "L01", "class_code": 1, "rings": [[[5, 5], [20, 5], [20, 20], [5, 20]]]},
                        {"building_id": "N01", "class_code": 2, "rings": [[[12, 12], [28, 12], [28, 28], [12, 28]]]},
                    ],
                )

    def test_finalize_writes_compatible_mask_six_visuals_and_offline_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels_root = tmp_path / "labels"
            review_root = tmp_path / "review"
            scene_dir, meta = _make_fake_scene_dir(labels_root, sid="demo_scene")
            fc = s25l.build_polygons_geojson(
                meta,
                [
                    {"building_id": "L01", "class_code": 1, "rings": [[[6, 6], [22, 6], [22, 20], [6, 20]]]},
                    {"building_id": "N01", "class_code": 2, "rings": [[[36, 36], [56, 36], [56, 54], [36, 54]]]},
                ],
            )
            updated = s25l.finalize_scene_label_artifacts(
                scene_dir,
                fc,
                labeler="test-agent-labeler",
                labeling_method="pixel_roof_polygons_test",
                review_dir=review_root / "demo_scene",
                qa_auditor="test-agent-qa",
                qa_status="audited_clean",
                qa_notes="Verified all roof boundaries.",
            )
            self.assertFalse(updated["reviewed"])
            self.assertEqual(updated["reviewer"], "pending_human_review")
            self.assertEqual(updated["labeled_counts"]["lost_buildings"], 1)
            self.assertEqual(updated["labeled_counts"]["new_buildings"], 1)
            self.assertFalse((labels_root / "freeze.json").exists())

            # Strict compatibility check with tinycd_loss_masks.read_mask
            mask = tlm.read_mask(scene_dir / "label.png", (0, 1, 2, 255))
            self.assertEqual(mask.shape, (64, 64))
            self.assertEqual(set(int(v) for v in np.unique(mask)), {0, 1, 2})

            for fname in (
                "01_t1_rgb.png",
                "02_t2_rgb.png",
                "03_t1_lost_polygons.png",
                "04_t2_new_polygons.png",
                "05_color_reference_mask.png",
                "06_zoom_crops.png",
            ):
                self.assertTrue((review_root / "demo_scene" / fname).is_file(), fname)

            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps({"scenes": [meta]}), encoding="utf-8")
            dis_path = tmp_path / "disagreements.json"
            dis_path.write_text(
                json.dumps(
                    {
                        "disagreements": [
                            {
                                "scene_id": "demo_scene",
                                "building_id": "L01",
                                "category": "roof_edge",
                                "finding": "Trimmed 1 px east eave",
                                "resolution": "Resolved in rev 2",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            gallery = s25l.build_review_gallery(
                manifest_path=manifest_path,
                labels_root=labels_root,
                review_root=review_root,
                disagreements_path=dis_path,
            )
            html_text = gallery.read_text(encoding="utf-8")
            self.assertIn("demo_scene/05_color_reference_mask.png", html_text)
            self.assertIn("reviewed=false", html_text)
            self.assertNotIn("http://", html_text)
            self.assertNotIn("https://", html_text)

    def test_local_stage25b_labels_and_gallery_invariants_if_present(self):
        if not s25b.DEFAULT_LABELS_ROOT.is_dir():
            self.skipTest("Local runs/stage25/labels not present")
        manifest = json.loads(s25b.DEFAULT_EVAL_MANIFEST.read_text(encoding="utf-8"))
        self.assertFalse((s25b.DEFAULT_LABELS_ROOT / "freeze.json").exists())

        labeled_count = 0
        for entry in manifest["scenes"]:
            sid = entry["id"]
            scene_dir = s25b.DEFAULT_LABELS_ROOT / sid
            label_path = scene_dir / "label.png"
            geojson_path = scene_dir / "polygons.geojson"
            if not label_path.is_file() or not geojson_path.is_file():
                continue
            labeled_count += 1
            meta = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertIs(meta["reviewed"], False, f"{sid}: reviewed must stay False before human approval")
            self.assertEqual(meta["reviewer"], "pending_human_review")
            for req_key in s25b.TINYCD_LOSS_MASKS_REQUIRED_KEYS:
                self.assertTrue(meta.get(req_key), f"{sid}: missing {req_key}")

            gj = json.loads(geojson_path.read_text(encoding="utf-8"))
            errs = s25l.validate_polygons_geojson(gj, width=int(meta["width"]), height=int(meta["height"]))
            self.assertEqual(errs, [], f"{sid}: GeoJSON validation errors: {errs}")

            mask = tlm.read_mask(label_path, (0, 1, 2, 255))
            reraster = s25l.rasterize_polygons(gj, width=int(meta["width"]), height=int(meta["height"]))
            self.assertTrue(np.array_equal(mask, reraster), f"{sid}: label.png differs from polygons.geojson")

            review_dir = s25l.DEFAULT_REVIEW_ROOT / sid
            for fname in (
                "01_t1_rgb.png",
                "02_t2_rgb.png",
                "03_t1_lost_polygons.png",
                "04_t2_new_polygons.png",
                "05_color_reference_mask.png",
                "06_zoom_crops.png",
            ):
                self.assertTrue((review_dir / fname).is_file(), f"{sid}: missing {fname}")

        if labeled_count:
            self.assertEqual(labeled_count, len(manifest["scenes"]))
            gallery_path = s25l.DEFAULT_REVIEW_ROOT / "gallery.html"
            self.assertTrue(gallery_path.is_file())
            html_text = gallery_path.read_text(encoding="utf-8")
            self.assertNotIn("http://", html_text)
            self.assertNotIn("https://", html_text)
            self.assertIn("reviewed=false", html_text)


if __name__ == "__main__":
    unittest.main()
