"""Tests for Stage 2.5B loss-eval dataset rules, safe checkpoint load, and staging."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from change_detection.scenes import prepare_custom_scenes as pcs
from change_detection.scenes import stage25b_loss_eval as s25b


def _sample_scene(
    sid="sample_ohio_loss",
    state="Ohio",
    crs="EPSG:26917",
    utm_bbox=None,
    shift_px=0.45,
    reviewed=False,
):
    utm_bbox = utm_bbox or [330000.0, 4425000.0, 330432.0, 4425432.0]
    wgs = [
        round(v, 6)
        for v in transform_bounds(CRS.from_string(crs), CRS.from_epsg(4326), *utm_bbox)
    ]
    return {
        "id": sid,
        "city": "Columbus",
        "state": state,
        "country": "USA",
        "group": "columbus_test_group",
        "scenario_bucket": "small_loss",
        "evidence_type": "missing_structures_observed",
        "source": "USDA Farm Service Agency (NAIP) via Microsoft Planetary Computer",
        "license": "Public Domain (U.S. Federal Government work, USDA Farm Service Agency)",
        "bbox": wgs,
        "utm_bbox": utm_bbox,
        "crs": crs,
        "t1_date": "2019-07-10",
        "t2_date": "2023-07-15",
        "t1_stac_item_id": "oh_t1",
        "t2_stac_item_id": "oh_t2",
        "t1_asset_url": "https://example.invalid/t1.tif",
        "t2_asset_url": "https://example.invalid/t2.tif",
        "native_resolution_m": 0.6,
        "target_resolution_m": 0.6,
        "width": 720,
        "height": 720,
        "alignment": {
            "method": "WarpedVRT bilinear + FFT gradient phase correlation",
            "measured_shift_px": {"dy": 0.3, "dx": 0.34, "euclidean_px": shift_px},
        },
        "reviewer": "pending_human_review",
        "reviewed": reviewed,
        "files": {
            "t1": {"path": f"runs/stage25/labels/{sid}/t1.png", "sha256": "a" * 64},
            "t2": {"path": f"runs/stage25/labels/{sid}/t2.png", "sha256": "b" * 64},
            "metadata": {"path": f"runs/stage25/labels/{sid}/metadata.json"},
        },
    }


class Stage25BLossEvalTests(unittest.TestCase):
    def test_validate_manifest_enforces_independence_alignment_and_unreviewed_state(self):
        custom_manifest = pcs.load_custom_scene_catalog()
        good = {"schema_version": 1, "scenes": [_sample_scene()]}
        self.assertEqual(s25b.validate_loss_eval_manifest(good, custom_manifest), [])

        # Rejects Texas (LEVIR-CD geographic exclusion)
        tx = {"schema_version": 1, "scenes": [_sample_scene(sid="tx_scene", state="Texas")]}
        tx_errs = s25b.validate_loss_eval_manifest(tx, custom_manifest)
        self.assertTrue(any("Texas" in e for e in tx_errs), tx_errs)

        # Rejects alignment > 1.2 px
        bad_align = {"schema_version": 1, "scenes": [_sample_scene(shift_px=1.35)]}
        align_errs = s25b.validate_loss_eval_manifest(bad_align, custom_manifest)
        self.assertTrue(any("alignment" in e for e in align_errs), align_errs)

        # Rejects premature reviewed=True
        premature = {"schema_version": 1, "scenes": [_sample_scene(reviewed=True)]}
        rev_errs = s25b.validate_loss_eval_manifest(premature, custom_manifest)
        self.assertTrue(any("reviewed" in e for e in rev_errs), rev_errs)

        # Rejects overlap with existing custom_scenes.json
        existing_scene = custom_manifest["scenes"][0]
        overlap_scene = _sample_scene(
            sid="overlaps_irvine",
            state="California",
            crs=existing_scene["crs"],
            utm_bbox=existing_scene["utm_bbox"],
        )
        ov_errs = s25b.validate_loss_eval_manifest({"scenes": [overlap_scene]}, custom_manifest)
        self.assertTrue(any("overlaps existing custom scene" in e for e in ov_errs), ov_errs)

    def test_fft_gradient_shift_recovers_known_translation(self):
        rng = np.random.default_rng(7)
        base = np.zeros((128, 128, 3), dtype=np.uint8)
        for _ in range(25):
            y0 = int(rng.integers(12, 100))
            x0 = int(rng.integers(12, 100))
            val = rng.integers(80, 240, size=3, dtype=np.uint8)
            base[y0 : y0 + 14, x0 : x0 + 18] = val
        shifted = np.roll(np.roll(base, 1, axis=0), -2, axis=1)
        dy, dx, dist = s25b.fft_gradient_shift(base, shifted)
        self.assertAlmostEqual(dy, -1.0, delta=0.25)
        self.assertAlmostEqual(dx, 2.0, delta=0.25)
        self.assertAlmostEqual(dist, np.hypot(1.0, 2.0), delta=0.25)

    def test_apply_rigid_subpixel_shift_cancels_known_offset(self):
        rng = np.random.default_rng(13)
        base = np.zeros((128, 128, 3), dtype=np.uint8)
        for _ in range(30):
            y0 = int(rng.integers(14, 98))
            x0 = int(rng.integers(14, 98))
            base[y0 : y0 + 12, x0 : x0 + 16] = rng.integers(70, 240, size=3, dtype=np.uint8)
        # Shift B by (+1, +1) -> sampling B at (x+1, y+1) restores alignment
        shifted = np.roll(np.roll(base, 1, axis=0), 1, axis=1)
        corrected = s25b.apply_rigid_subpixel_shift(shifted, sample_dx=1.0, sample_dy=1.0)
        _, _, dist_before = s25b.fft_gradient_shift(base, shifted)
        _, _, dist_after = s25b.fft_gradient_shift(base, corrected)
        self.assertGreater(dist_before, 1.1)
        self.assertLess(dist_after, 0.25)

    def test_summarize_label_mask_validates_codes_and_uncertain_ratio(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[0:2, 0:5] = 1
        mask[2:4, 0:5] = 2
        mask[9, :] = 255
        summary = s25b.summarize_label_mask(mask)
        self.assertEqual(summary["total_pixels"], 100)
        self.assertEqual(summary["evaluable_pixels"], 90)
        self.assertEqual(summary["class_pixels"], {"0": 70, "1": 10, "2": 10, "255": 10})
        self.assertAlmostEqual(summary["uncertain_ratio"], 0.10, places=6)

        bad = np.array([[0, 3]], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Unexpected mask codes"):
            s25b.summarize_label_mask(bad)

    def test_prepare_preserves_existing_valid_files_on_hash_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels_root = tmp_path / "labels"
            sid = "safe_scene"
            good_t1 = np.full((64, 64, 3), 60, dtype=np.uint8)
            good_t2 = np.full((64, 64, 3), 180, dtype=np.uint8)
            bad_t2 = np.full((64, 64, 3), 15, dtype=np.uint8)
            scene_dir = labels_root / sid
            scene_dir.mkdir(parents=True)
            t1_path = scene_dir / "t1.png"
            t2_path = scene_dir / "t2.png"
            meta_path = scene_dir / "metadata.json"
            Image.fromarray(good_t1, mode="RGB").save(t1_path, format="PNG", compress_level=6)
            Image.fromarray(good_t2, mode="RGB").save(t2_path, format="PNG", compress_level=6)
            t1_sha = pcs.sha256_file(t1_path)
            t2_sha = pcs.sha256_file(t2_path)
            meta_path.write_text('{"reviewed": false}\n', encoding="utf-8")

            scene = _sample_scene(sid=sid, utm_bbox=[330000.0, 4425000.0, 330038.4, 4425038.4])
            scene["width"] = 64
            scene["height"] = 64
            scene["files"]["t1"]["sha256"] = t1_sha
            scene["files"]["t2"]["sha256"] = t2_sha
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps({"scenes": [scene]}), encoding="utf-8")

            orig_t1 = t1_path.read_bytes()
            orig_t2 = t2_path.read_bytes()
            with (
                mock.patch.object(pcs, "_fetch_naip_sas_token", return_value="sig=fake"),
                mock.patch.object(
                    pcs,
                    "_read_aligned_cog_rgb",
                    side_effect=[(good_t1, {"is_tiled": True}), (bad_t2, {"is_tiled": True})],
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "t2.png SHA-256 mismatch"):
                    s25b.prepare_loss_eval_scenes(
                        manifest_path=manifest_path,
                        labels_root=labels_root,
                        force=True,
                    )

            self.assertEqual(t1_path.read_bytes(), orig_t1)
            self.assertEqual(t2_path.read_bytes(), orig_t2)
            self.assertEqual(meta_path.read_text(encoding="utf-8"), '{"reviewed": false}\n')
            self.assertEqual([p.name for p in scene_dir.iterdir() if ".tmp." in p.name], [])

    def test_stage25_primary_checkpoint_safe_load_if_present(self):
        if not s25b.STAGE25_PRIMARY_CHECKPOINT.is_file():
            self.skipTest("Local artifacts/tinycd/epoch_40-485be246.pt not installed")
        info = s25b.verify_primary_checkpoint_safe()
        self.assertEqual(info["epoch"], 40)
        self.assertEqual(info["sha256"], s25b.STAGE25_PRIMARY_SHA256)
        self.assertGreater(info["param_count"], 200000)

    def test_tracked_stage25b_manifest_and_local_scenes_offline(self):
        self.assertTrue(s25b.DEFAULT_EVAL_MANIFEST.is_file())
        raw_text = s25b.DEFAULT_EVAL_MANIFEST.read_text(encoding="utf-8")
        for ch in ("—", "–", "â", "î", "û", "Â", "Î", "Û"):
            self.assertNotIn(ch, raw_text, f"Unexpected character {ch!r} in stage25b_loss_eval.json")
        manifest = json.loads(raw_text)
        custom_manifest = pcs.load_custom_scene_catalog()
        errors = s25b.validate_loss_eval_manifest(manifest, custom_manifest, require_hashes=True)
        self.assertEqual(errors, [], f"Tracked manifest errors: {errors}")

        scenes = manifest["scenes"]
        self.assertGreaterEqual(len(scenes), 5)
        self.assertGreaterEqual(len({(s["city"], s["state"]) for s in scenes}), 3)

        if s25b.DEFAULT_LABELS_ROOT.is_dir():
            self.assertFalse((s25b.DEFAULT_LABELS_ROOT / "freeze.json").exists())
            res = s25b.prepare_loss_eval_scenes(
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                labels_root=s25b.DEFAULT_LABELS_ROOT,
                check_only=True,
            )
            for sid, info in res.items():
                self.assertEqual(info["status"], "skipped_verified", f"{sid}: {info}")

    def test_unified_external_demo_catalog_combines_16_scenes_across_5_categories(self):
        all_scenes = s25b.load_external_demo_scenes()
        self.assertEqual(len(all_scenes), 16)
        self.assertEqual(len({s["id"] for s in all_scenes}), 16)
        categories = {s["category_tr"] for s in all_scenes}
        self.assertEqual(categories, set(s25b.DEMO_CATEGORIES_TR))
        custom_only = [s for s in all_scenes if s["catalog_source"] == "custom_scenes"]
        stage25b_only = [s for s in all_scenes if s["catalog_source"] == "stage25b_loss_eval"]
        self.assertEqual(len(custom_only), 7)
        self.assertEqual(len(stage25b_only), 9)
        self.assertTrue(all(not s["has_reference"] for s in custom_only))
        if s25b.DEFAULT_LABELS_ROOT.is_dir():
            self.assertTrue(all(s["has_reference"] for s in stage25b_only))
            self.assertTrue(all(Path(s["t1_path"]).is_file() and Path(s["t2_path"]).is_file() for s in stage25b_only))

    def test_catalog_load_does_not_require_rasterio_or_certifi(self):
        probe = (
            "import sys; "
            "sys.modules['rasterio'] = None; "
            "sys.modules['rasterio.crs'] = None; "
            "sys.modules['rasterio.warp'] = None; "
            "sys.modules['certifi'] = None; "
            "sys.modules['torch'] = None; "
            "import stage25b_loss_eval as s25b; "
            "scenes = s25b.load_external_demo_scenes(); "
            "assert len(scenes) == 16, len(scenes); "
            "print(len(scenes))"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=str(s25b.REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "16")


if __name__ == "__main__":
    unittest.main()
