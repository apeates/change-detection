import json
from pathlib import Path
import re
import socket
import tempfile
import unittest
from unittest import mock
import urllib.request

import numpy as np
from PIL import Image

from change_detection.scenes import prepare_custom_scenes as pcs


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FORBIDDEN_STYLE_CHARS = ("—", "–", "â", "î", "û", "Â", "Î", "Û")
FORBIDDEN_AI_TERMS = ("claude", "chatgpt", "openai", "gemini", "antigravity", "copilot")

ALLOWED_CHANGE_TYPES = {
    "new_building_construction",
    "verified_building_demolition",
    "missing_structures_observed",
    "stable_buildings_seasonal_shadow",
}

REQUIRED_SCENE_FIELDS = (
    "id",
    "display_name_tr",
    "display_name_en",
    "short_note_tr",
    "change_type",
    "t1_date",
    "t2_date",
    "t1_datetime_utc",
    "t2_datetime_utc",
    "provider",
    "collection_url",
    "stac_collection_url",
    "license",
    "license_url",
    "attribution",
    "redistribution_allowed",
    "redistribution_note",
    "t1_stac_item_id",
    "t1_source_url",
    "t1_asset_url",
    "t2_stac_item_id",
    "t2_source_url",
    "t2_asset_url",
    "crs",
    "native_resolution_m",
    "target_resolution_m",
    "width",
    "height",
    "utm_bbox",
    "wgs84_bbox",
    "ground_extent_m",
    "selection_rationale",
    "alignment_check",
    "files",
)


def _write_png_and_hash(path: Path, array: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path, format="PNG", compress_level=6)
    return pcs.sha256_file(path)


class CustomScenesCatalogTests(unittest.TestCase):
    def test_catalog_schema_provenance_and_style(self):
        raw_text = pcs.DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8")
        for ch in FORBIDDEN_STYLE_CHARS:
            self.assertNotIn(ch, raw_text, f"Unexpected character {ch!r} in custom_scenes.json")
        lowered = raw_text.lower()
        for term in FORBIDDEN_AI_TERMS:
            self.assertNotIn(term, lowered, f"Unexpected term {term!r} in custom_scenes.json")

        catalog = pcs.load_custom_scene_catalog()
        self.assertEqual(catalog["schema_version"], 1)
        self.assertEqual(catalog["output_root"], "artifacts/custom_scenes")
        self.assertIn("redistribution_policy", catalog)
        self.assertTrue(catalog["redistribution_policy"]["recommended_git_tracking"])

        scenes = catalog["scenes"]
        expected_ids = [
            "irvine_great_park_construction",
            "commerce_city_reunion_construction",
            "meridian_subdivision_construction",
            "south_jordan_daybreak_construction",
            "sacramento_twin_rivers_demolition",
            "south_jordan_founders_park_seasonal",
            "fargo_river_drive_missing_structures",
        ]
        self.assertEqual([scene["id"] for scene in scenes], expected_ids)
        seen_ids = set()
        for scene in scenes:
            for field in REQUIRED_SCENE_FIELDS:
                self.assertIn(field, scene, f"Missing {field!r} in scene {scene.get('id')}")
            sid = scene["id"]
            self.assertNotIn(sid, seen_ids)
            seen_ids.add(sid)
            self.assertIn(scene["change_type"], ALLOWED_CHANGE_TYPES)
            if scene["change_type"] == "verified_building_demolition":
                source_note = str(scene.get("demolition_verification_source", ""))
                self.assertIn("https://", source_note, f"{sid} must cite independent demolition verification")

            self.assertRegex(scene["t1_date"], DATE_RE)
            self.assertRegex(scene["t2_date"], DATE_RE)
            self.assertLess(scene["t1_date"], scene["t2_date"])

            for url_key in ("collection_url", "license_url", "t1_source_url", "t2_source_url", "t1_asset_url", "t2_asset_url"):
                self.assertTrue(
                    str(scene[url_key]).startswith("https://"),
                    f"{sid}.{url_key} must be an https URL",
                )

            self.assertTrue(scene["display_name_tr"].strip())
            self.assertTrue(scene["provider"].strip())
            self.assertTrue(scene["attribution"].strip())
            self.assertTrue(scene["selection_rationale"].strip())

            width, height = int(scene["width"]), int(scene["height"])
            self.assertGreaterEqual(width, 64)
            self.assertLessEqual(width, 2048)
            self.assertGreaterEqual(height, 64)
            self.assertLessEqual(height, 2048)

            res = float(scene["target_resolution_m"])
            self.assertGreater(res, 0.0)
            minx, miny, maxx, maxy = scene["utm_bbox"]
            self.assertEqual(round((maxx - minx) / res), width)
            self.assertEqual(round((maxy - miny) / res), height)
            self.assertAlmostEqual(scene["ground_extent_m"][0], round(width * res, 1), places=3)
            self.assertAlmostEqual(scene["ground_extent_m"][1], round(height * res, 1), places=3)

            files = scene["files"]
            self.assertRegex(files["t1"]["sha256"], SHA256_RE)
            self.assertRegex(files["t2"]["sha256"], SHA256_RE)
            self.assertTrue(files["t1"]["path"].endswith(f"{sid}/t1.png"))
            self.assertTrue(files["t2"]["path"].endswith(f"{sid}/t2.png"))
            self.assertTrue(files["metadata"]["path"].endswith(f"{sid}/metadata.json"))

        by_id = {scene["id"]: scene for scene in scenes}
        c_minx, c_miny, c_maxx, c_maxy = by_id["south_jordan_daybreak_construction"]["utm_bbox"]
        s_minx, s_miny, s_maxx, s_maxy = by_id["south_jordan_founders_park_seasonal"]["utm_bbox"]
        disjoint = (c_maxx <= s_minx) or (s_maxx <= c_minx) or (c_maxy <= s_miny) or (s_maxy <= c_miny)
        self.assertTrue(disjoint, "South Jordan construction and seasonal scenes must be spatially disjoint")

    def test_skip_verified_and_check_only_are_strictly_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_root = tmp_path / "custom_scenes"
            scene_id = "sample_scene"
            t1_arr = np.full((64, 80, 3), 90, dtype=np.uint8)
            t2_arr = np.full((64, 80, 3), 180, dtype=np.uint8)
            t1_sha = _write_png_and_hash(out_root / scene_id / "t1.png", t1_arr)
            t2_sha = _write_png_and_hash(out_root / scene_id / "t2.png", t2_arr)
            meta_path = out_root / scene_id / "metadata.json"
            meta_path.write_text('{"id": "sample_scene"}\n', encoding="utf-8")

            manifest = {
                "schema_version": 1,
                "output_root": str(out_root),
                "scenes": [
                    {
                        "id": scene_id,
                        "t1_date": "2020-05-01",
                        "t2_date": "2024-05-01",
                        "t1_asset_url": "https://example.invalid/t1.tif",
                        "t2_asset_url": "https://example.invalid/t2.tif",
                        "crs": "EPSG:26911",
                        "target_resolution_m": 0.6,
                        "width": 80,
                        "height": 64,
                        "utm_bbox": [0.0, 0.0, 48.0, 38.4],
                        "files": {
                            "t1": {"path": f"{scene_id}/t1.png", "sha256": t1_sha},
                            "t2": {"path": f"{scene_id}/t2.png", "sha256": t2_sha},
                            "metadata": {"path": f"{scene_id}/metadata.json"},
                        },
                    }
                ],
            }
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with (
                mock.patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")),
                mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("network forbidden")),
                mock.patch.object(pcs, "_fetch_naip_sas_token", side_effect=AssertionError("sas forbidden")),
                mock.patch.object(pcs, "_read_aligned_cog_rgb", side_effect=AssertionError("cog read forbidden")),
            ):
                ready, reason = pcs.is_scene_ready(manifest["scenes"][0], output_root=out_root)
                self.assertTrue(ready)
                self.assertEqual(reason, "verified")

                res = pcs.prepare_custom_scenes(manifest_path=manifest_path, output_root=out_root)
                self.assertEqual(res[scene_id]["status"], "skipped_verified")

                code = pcs.main(
                    ["--manifest", str(manifest_path), "--output-root", str(out_root), "--check-only"]
                )
                self.assertEqual(code, 0)

    def test_check_only_catches_missing_and_corrupt_files_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_root = tmp_path / "custom_scenes"
            scene_id = "sample_scene"
            t1_arr = np.full((64, 64, 3), 50, dtype=np.uint8)
            t2_arr = np.full((64, 64, 3), 200, dtype=np.uint8)
            t1_sha = _write_png_and_hash(out_root / scene_id / "t1.png", t1_arr)
            t2_sha = _write_png_and_hash(out_root / scene_id / "t2.png", t2_arr)
            (out_root / scene_id / "metadata.json").write_text("{}\n", encoding="utf-8")

            manifest = {
                "schema_version": 1,
                "output_root": str(out_root),
                "scenes": [
                    {
                        "id": scene_id,
                        "files": {
                            "t1": {"path": f"{scene_id}/t1.png", "sha256": t1_sha},
                            "t2": {"path": f"{scene_id}/t2.png", "sha256": t2_sha},
                            "metadata": {"path": f"{scene_id}/metadata.json"},
                        },
                    }
                ],
            }
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            # Corrupt t2.png
            _write_png_and_hash(out_root / scene_id / "t2.png", np.zeros((64, 64, 3), dtype=np.uint8))
            with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("network forbidden")):
                ready, reason = pcs.is_scene_ready(manifest["scenes"][0], output_root=out_root)
                self.assertFalse(ready)
                self.assertIn("sha256 mismatch", reason)
                self.assertEqual(
                    pcs.main(["--manifest", str(manifest_path), "--output-root", str(out_root), "--check-only"]),
                    1,
                )

            # Missing t2.png
            (out_root / scene_id / "t2.png").unlink()
            with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("network forbidden")):
                ready, reason = pcs.is_scene_ready(manifest["scenes"][0], output_root=out_root)
                self.assertFalse(ready)
                self.assertIn("missing t2.png", reason)
                self.assertEqual(
                    pcs.main(["--manifest", str(manifest_path), "--output-root", str(out_root), "--check-only"]),
                    1,
                )

    def test_prepare_writes_verified_files_and_skips_second_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_root = tmp_path / "custom_scenes"
            scene_id = "mock_scene"
            t1_arr = np.full((64, 80, 3), 33, dtype=np.uint8)
            t2_arr = np.full((64, 80, 3), 211, dtype=np.uint8)
            # Precompute deterministic PNG hashes using a scratch path
            ref_t1 = _write_png_and_hash(tmp_path / "ref_t1.png", t1_arr)
            ref_t2 = _write_png_and_hash(tmp_path / "ref_t2.png", t2_arr)

            manifest = {
                "schema_version": 1,
                "output_root": str(out_root),
                "scenes": [
                    {
                        "id": scene_id,
                        "t1_date": "2019-06-14",
                        "t2_date": "2025-06-07",
                        "t1_asset_url": "https://example.invalid/t1.tif",
                        "t2_asset_url": "https://example.invalid/t2.tif",
                        "crs": "EPSG:26912",
                        "target_resolution_m": 0.6,
                        "width": 80,
                        "height": 64,
                        "utm_bbox": [0.0, 0.0, 48.0, 38.4],
                        "files": {
                            "t1": {"path": f"{scene_id}/t1.png", "sha256": ref_t1},
                            "t2": {"path": f"{scene_id}/t2.png", "sha256": ref_t2},
                            "metadata": {"path": f"{scene_id}/metadata.json"},
                        },
                    }
                ],
            }
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            fake_info = {"crs": "EPSG:26912", "is_tiled": True}
            with (
                mock.patch.object(pcs, "_fetch_naip_sas_token", return_value="sig=fake") as mock_sas,
                mock.patch.object(
                    pcs,
                    "_read_aligned_cog_rgb",
                    side_effect=[(t1_arr, fake_info), (t2_arr, fake_info)],
                ) as mock_read,
            ):
                first = pcs.prepare_custom_scenes(manifest_path=manifest_path, output_root=out_root)
                self.assertEqual(first[scene_id]["status"], "prepared")
                self.assertEqual(first[scene_id]["t1_sha256"], ref_t1)
                self.assertEqual(first[scene_id]["t2_sha256"], ref_t2)
                self.assertEqual(mock_sas.call_count, 1)
                self.assertEqual(mock_read.call_count, 2)

                # Second call must skip without calling SAS or COG reader again
                second = pcs.prepare_custom_scenes(manifest_path=manifest_path, output_root=out_root)
                self.assertEqual(second[scene_id]["status"], "skipped_verified")
                self.assertEqual(mock_sas.call_count, 1)
                self.assertEqual(mock_read.call_count, 2)

    def test_failed_hash_verification_preserves_existing_valid_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_root = tmp_path / "custom_scenes"
            scene_id = "protected_scene"
            good_t1 = np.full((64, 80, 3), 40, dtype=np.uint8)
            good_t2 = np.full((64, 80, 3), 190, dtype=np.uint8)
            bad_t2 = np.full((64, 80, 3), 12, dtype=np.uint8)
            t1_path = out_root / scene_id / "t1.png"
            t2_path = out_root / scene_id / "t2.png"
            meta_path = out_root / scene_id / "metadata.json"

            ref_t1 = _write_png_and_hash(t1_path, good_t1)
            ref_t2 = _write_png_and_hash(t2_path, good_t2)
            original_meta = '{"id": "protected_scene", "verified": true}\n'
            meta_path.write_text(original_meta, encoding="utf-8")
            original_t1_bytes = t1_path.read_bytes()
            original_t2_bytes = t2_path.read_bytes()

            manifest = {
                "schema_version": 1,
                "output_root": str(out_root),
                "scenes": [
                    {
                        "id": scene_id,
                        "t1_date": "2019-06-14",
                        "t2_date": "2025-06-07",
                        "t1_asset_url": "https://example.invalid/t1.tif",
                        "t2_asset_url": "https://example.invalid/t2.tif",
                        "crs": "EPSG:26912",
                        "target_resolution_m": 0.6,
                        "width": 80,
                        "height": 64,
                        "utm_bbox": [0.0, 0.0, 48.0, 38.4],
                        "files": {
                            "t1": {"path": f"{scene_id}/t1.png", "sha256": ref_t1},
                            "t2": {"path": f"{scene_id}/t2.png", "sha256": ref_t2},
                            "metadata": {"path": f"{scene_id}/metadata.json"},
                        },
                    }
                ],
            }
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            fake_info = {"crs": "EPSG:26912", "is_tiled": True}
            with (
                mock.patch.object(pcs, "_fetch_naip_sas_token", return_value="sig=fake"),
                mock.patch.object(
                    pcs,
                    "_read_aligned_cog_rgb",
                    side_effect=[(good_t1, fake_info), (bad_t2, fake_info)],
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "t2.png SHA-256 mismatch"):
                    pcs.prepare_custom_scenes(
                        manifest_path=manifest_path,
                        output_root=out_root,
                        force=True,
                    )

            self.assertEqual(t1_path.read_bytes(), original_t1_bytes)
            self.assertEqual(t2_path.read_bytes(), original_t2_bytes)
            self.assertEqual(meta_path.read_text(encoding="utf-8"), original_meta)
            leftovers = [p.name for p in (out_root / scene_id).iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])

    def test_local_prepared_scenes_verify_if_present(self):
        catalog = pcs.load_custom_scene_catalog()
        if not pcs.DEFAULT_OUTPUT_ROOT.is_dir():
            self.skipTest("Local artifacts/custom_scenes not prepared")
        with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("network forbidden")):
            self.assertFalse((pcs.DEFAULT_OUTPUT_ROOT / "mesa_fiesta_mall_demolition").exists())
            for scene in catalog["scenes"]:
                ready, reason = pcs.is_scene_ready(scene)
                self.assertTrue(ready, f"{scene['id']} failed local check: {reason}")


if __name__ == "__main__":
    unittest.main()
