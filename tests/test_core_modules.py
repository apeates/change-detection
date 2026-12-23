"""Characterization tests for lightweight change_detection core & leaf modules."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from change_detection.constants import SEMANTIC_COLORS_RGB
from change_detection.evaluation.metrics import (
    COUNT_FIELDS,
    ReferenceSpec,
    change_counts,
    change_counts_with_ignore,
    change_metrics,
    classify_reference_scoring_state,
    count_regions,
    metrics_from_counts,
    metrics_from_counts_with_ignore,
    predict_change,
    resampled_f1,
    score_prediction,
    summarize_prediction_mask,
)
from change_detection.models.unet_inference import batch_tiles, predict_tiled_logits
from change_detection.paths import REPO_ROOT
from change_detection.scenes.external_catalog import (
    load_external_demo_scenes,
    resolve_external_scene_image_paths,
    resolve_external_scene_record,
)


def _hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    cleaned = hex_code.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


class CoreModulesTests(unittest.TestCase):
    def test_lightweight_modules_do_not_pull_heavy_deps(self):
        probe = (
            "import sys, change_detection, change_detection.paths, "
            "change_detection.constants, change_detection.scenes.external_catalog, "
            "change_detection.evaluation.metrics, studio.backend.scenes, studio.backend.uploads; "
            "heavy = [m for m in ('torch', 'matplotlib', 'fastapi', 'streamlit', 'rasterio') if m in sys.modules]; "
            "assert not heavy, f'Unexpected heavy imports: {heavy}'"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_semantic_palette_matches_frontend_design_system_and_tokens_css(self):
        ds_text = (REPO_ROOT / "studio" / "frontend" / "src" / "designSystem.ts").read_text(encoding="utf-8")
        css_text = (REPO_ROOT / "studio" / "frontend" / "src" / "styles" / "tokens.css").read_text(encoding="utf-8")

        ts_map = {
            "prediction": "prediction",
            "tp": "tp",
            "fn": "fn",
            "fp": "fp",
            "excluded": "excluded",
            "ref_lost": "refLost",
            "ref_new": "refNew",
        }
        css_map = {
            "prediction": "--semantic-prediction",
            "tp": "--semantic-tp",
            "fn": "--semantic-fn",
            "fp": "--semantic-fp",
            "excluded": "--semantic-excluded",
            "ref_lost": "--semantic-lost",
            "ref_new": "--semantic-new",
        }
        for key, expected_rgb in SEMANTIC_COLORS_RGB.items():
            ts_match = re.search(rf"\b{ts_map[key]}:\s*\"(#[0-9a-fA-F]{{6}})\"", ds_text)
            self.assertIsNotNone(ts_match, f"Missing {ts_map[key]} in designSystem.ts")
            self.assertEqual(_hex_to_rgb(ts_match.group(1)), expected_rgb)

            css_match = re.search(rf"{re.escape(css_map[key])}:\s*(#[0-9a-fA-F]{{6}})", css_text)
            self.assertIsNotNone(css_match, f"Missing {css_map[key]} in tokens.css")
            self.assertEqual(_hex_to_rgb(css_match.group(1)), expected_rgb)

    def test_metrics_and_ignore_rules(self):
        before = np.zeros((8, 8, 3), dtype=np.uint8)
        after = np.zeros((8, 8, 3), dtype=np.uint8)
        after[0:2, 0:2] = 60
        pred = predict_change(before, after, 30)
        self.assertEqual(int(pred.sum()), 4)

        ref = np.zeros((8, 8), dtype=bool)
        ref[0:2, 0:1] = True  # 2 TP, 2 FP, 0 FN
        counts = change_counts(pred, ref)
        self.assertEqual(counts, {"tp": 2, "fp": 2, "fn": 0})
        self.assertEqual(COUNT_FIELDS, ("tp", "fp", "fn"))
        self.assertAlmostEqual(change_metrics(pred, ref)["Precision"], 0.5)
        self.assertAlmostEqual(metrics_from_counts(0, 0, 0)["F1"], 0.0)

        label_mask = np.zeros((8, 8), dtype=np.uint8)
        label_mask[0:2, 0:1] = 1
        label_mask[4:6, 4:6] = 255
        pred_with_ignored = pred.copy()
        pred_with_ignored[4:6, 4:6] = True
        ign_counts = change_counts_with_ignore(pred_with_ignored, label_mask, full_coverage=True)
        self.assertEqual(ign_counts["tp"], 2)
        self.assertEqual(ign_counts["fp"], 2)
        self.assertEqual(ign_counts["excluded_pixels"], 4)
        self.assertEqual(classify_reference_scoring_state(ign_counts), "has_change")

        partial_counts, partial_metrics = score_prediction(
            pred_with_ignored, label_mask > 0, label_mask=label_mask, full_coverage=False
        )
        self.assertIsNone(partial_counts["fp"])
        self.assertIsNone(partial_metrics["Precision"])
        self.assertIsNone(partial_metrics["F1"])
        self.assertIsNone(partial_metrics["IoU"])
        self.assertAlmostEqual(partial_metrics["Recall"], 1.0)
        self.assertEqual(classify_reference_scoring_state(partial_counts), "partial_or_unknown")

        all_ign = np.full((8, 8), 255, dtype=np.uint8)
        all_ign_counts = change_counts_with_ignore(pred, all_ign, full_coverage=True)
        self.assertEqual(classify_reference_scoring_state(all_ign_counts), "all_excluded")
        self.assertIsNone(metrics_from_counts_with_ignore(all_ign_counts)["Recall"])

        arr = np.array([[2, 2, 0], [4, 0, 2]], dtype=np.int64)
        f1s = resampled_f1(arr, np.array([[0, 1]]))
        self.assertEqual(f1s.shape, (1,))

        reg = count_regions(pred, min_pixels=2)
        self.assertEqual(reg, {"count": 1, "total_pixels": 4, "filtered_pixels": 4})
        summary = summarize_prediction_mask(pred, min_region_pixels=2, regions=reg)
        self.assertEqual(summary["region_count"], 1)
        spec = ReferenceSpec(has_reference=False)
        self.assertFalse(spec.has_reference)

    def test_predict_tiled_logits_no_dummy_mask(self):
        class ConstantLogitModel:
            def __call__(self, x):
                b, _, h, w = x.shape
                return torch.full((b, 1, h, w), 1.5, dtype=torch.float32)

        before = np.zeros((256, 512, 3), dtype=np.uint8)
        after = np.full((256, 512, 3), 255, dtype=np.uint8)
        logits = predict_tiled_logits(ConstantLogitModel(), before, after, batch_size=2, device="cpu")
        self.assertEqual(logits.shape, (256, 512))
        self.assertTrue(np.allclose(logits, 1.5))
        self.assertEqual(len(list(batch_tiles(range(5), 2))), 3)

    def test_external_catalog_single_scene_and_image_path_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels_root = root / "labels"
            ann_root = root / "ann"
            custom_root = root / "custom_scenes"

            custom_manifest = root / "custom_scenes.json"
            custom_manifest.write_text(
                json.dumps(
                    {
                        "scenes": [
                            {
                                "id": f"custom_{i}",
                                "display_name_tr": f"Custom {i}",
                                "t1_date": "2020-01-01",
                                "t2_date": "2022-01-01",
                                "provider": "NAIP",
                                "license": "PD",
                                "license_url": "https://example.org",
                                "target_resolution_m": 0.6,
                                "ground_extent_m": [614.4, 614.4],
                                "width": 1024,
                                "height": 1024,
                                "crs": "EPSG:32610",
                                "change_type": "new_building_construction",
                            }
                            for i in range(7)
                        ]
                    }
                ),
                encoding="utf-8",
            )

            s25_scenes = []
            for i in range(9):
                sid = f"s25_{i}"
                sdir = labels_root / sid
                sdir.mkdir(parents=True)
                lbl_path = sdir / "label.png"
                Image.fromarray(np.zeros((16, 16), dtype=np.uint8), "L").save(lbl_path)
                lbl_sha = hashlib.sha256(lbl_path.read_bytes()).hexdigest()
                (sdir / "metadata.json").write_text(json.dumps({"reviewed": False}), encoding="utf-8")
                adir = ann_root / sid
                adir.mkdir(parents=True)
                (adir / "annotation.json").write_text(
                    json.dumps(
                        {
                            "scene_id": sid,
                            "width": 16,
                            "height": 16,
                            "reviewed": False,
                            "files": {"label": {"sha256": lbl_sha}},
                        }
                    ),
                    encoding="utf-8",
                )
                s25_scenes.append(
                    {
                        "id": sid,
                        "display_name_tr": f"S25 {i}",
                        "city": "City",
                        "state": "CO",
                        "scenario_bucket": "mixed_change",
                        "t1_date": "2019-07-01",
                        "t2_date": "2023-07-01",
                        "source": "NAIP",
                        "license": "PD",
                        "license_url": "https://example.org",
                        "target_resolution_m": 0.6,
                        "ground_extent_m": [9.6, 9.6],
                        "width": 16,
                        "height": 16,
                        "crs": "EPSG:32613",
                        "demo_catalog": {"included": True, "reference_coverage": "full_frame"},
                    }
                )
            s25_manifest = root / "stage25b_loss_eval.json"
            s25_manifest.write_text(json.dumps({"scenes": s25_scenes}), encoding="utf-8")

            real_loads = json.loads
            calls = []

            def counting_loads(text, *args, **kwargs):
                calls.append(1)
                return real_loads(text, *args, **kwargs)

            with mock.patch("change_detection.scenes.external_catalog.json.loads", side_effect=counting_loads):
                full_catalog = load_external_demo_scenes(
                    custom_manifest_path=custom_manifest,
                    custom_root=custom_root,
                    stage25b_manifest_path=s25_manifest,
                    labels_root=labels_root,
                    annotation_package_root=ann_root,
                )
                full_reads = len(calls)
                self.assertEqual(len(full_catalog), 16)
                self.assertEqual(full_reads, 20)

                calls.clear()
                single = resolve_external_scene_record(
                    "s25_3",
                    custom_manifest_path=custom_manifest,
                    custom_root=custom_root,
                    stage25b_manifest_path=s25_manifest,
                    labels_root=labels_root,
                    annotation_package_root=ann_root,
                )
                self.assertIsNotNone(single)
                self.assertLessEqual(len(calls), 4)
                expected_full = next(s for s in full_catalog if s["id"] == "s25_3")
                self.assertEqual(single, expected_full)

                calls.clear()
                paths = resolve_external_scene_image_paths(
                    "s25_3",
                    custom_manifest_path=custom_manifest,
                    custom_root=custom_root,
                    stage25b_manifest_path=s25_manifest,
                    labels_root=labels_root,
                )
                self.assertEqual(paths, (labels_root / "s25_3" / "t1.png", labels_root / "s25_3" / "t2.png"))
                self.assertEqual(len(calls), 2)

            with mock.patch.dict(
                os.environ,
                {"CUSTOM_SCENES_ROOT": str(custom_root), "STAGE25B_LABELS_ROOT": str(labels_root)},
            ):
                env_paths = resolve_external_scene_image_paths(
                    "custom_0",
                    custom_manifest_path=custom_manifest,
                    stage25b_manifest_path=s25_manifest,
                )
                self.assertEqual(env_paths, (custom_root / "custom_0" / "t1.png", custom_root / "custom_0" / "t2.png"))

    def test_studio_scenes_h1_manifest_cache_invalidation_and_live_missing_files(self):
        from studio.backend.scenes import (
            ManifestCache,
            SceneCatalogConfig,
            list_scenes,
            resolve_scene_image_path,
            resolve_scene_internal,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels_root = root / "labels"
            ann_root = root / "ann"
            custom_root = root / "custom_scenes"
            custom_manifest = root / "custom_scenes.json"
            custom_manifest.write_text(json.dumps({"scenes": []}), encoding="utf-8")

            s25_scenes = []
            for i in range(9):
                sid = f"denver_case_{i}"
                sdir = labels_root / sid
                sdir.mkdir(parents=True)
                Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), "RGB").save(sdir / "t1.png")
                Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), "RGB").save(sdir / "t2.png")
                lbl_path = sdir / "label.png"
                Image.fromarray(np.zeros((16, 16), dtype=np.uint8), "L").save(lbl_path)
                lbl_sha = hashlib.sha256(lbl_path.read_bytes()).hexdigest()
                (sdir / "metadata.json").write_text(json.dumps({"reviewed": False}), encoding="utf-8")
                adir = ann_root / sid
                adir.mkdir(parents=True)
                (adir / "annotation.json").write_text(
                    json.dumps(
                        {
                            "scene_id": sid,
                            "width": 16,
                            "height": 16,
                            "reviewed": False,
                            "files": {"label": {"sha256": lbl_sha}},
                        }
                    ),
                    encoding="utf-8",
                )
                s25_scenes.append(
                    {
                        "id": sid,
                        "display_name_tr": f"Denver {i}",
                        "city": "Denver",
                        "state": "CO",
                        "scenario_bucket": "mixed_change",
                        "t1_date": "2019-07-01",
                        "t2_date": "2023-07-01",
                        "source": "NAIP",
                        "license": "PD",
                        "license_url": "https://example.org",
                        "target_resolution_m": 0.6,
                        "ground_extent_m": [9.6, 9.6],
                        "width": 16,
                        "height": 16,
                        "crs": "EPSG:32613",
                        "demo_catalog": {"included": True, "reference_coverage": "full_frame"},
                    }
                )
            s25_manifest = root / "stage25b_loss_eval.json"
            s25_manifest.write_text(json.dumps({"scenes": s25_scenes}), encoding="utf-8")

            cfg = SceneCatalogConfig(
                custom_manifest_path=custom_manifest,
                custom_root=custom_root,
                stage25b_manifest_path=s25_manifest,
                labels_root=labels_root,
                annotation_package_root=ann_root,
            )
            cache = ManifestCache()

            real_ext_loads = json.loads
            ext_reads: list[str] = []

            def track_ext_loads(text, *args, **kwargs):
                ext_reads.append(text[:40])
                return real_ext_loads(text, *args, **kwargs)

            with mock.patch("change_detection.scenes.external_catalog.json.loads", side_effect=track_ext_loads):
                resolved = resolve_scene_internal("denver_case_4", config=cfg)
                self.assertIsNotNone(resolved)
                self.assertLessEqual(len(ext_reads), 4)

                # First thumbnail path resolution parses only the 2 manifests (0 annotation/metadata JSON reads!)
                ext_reads.clear()
                img_path = resolve_scene_image_path("denver_case_4", "t2", config=cfg, manifest_cache=cache)
                self.assertEqual(img_path, labels_root / "denver_case_4" / "t2.png")
                self.assertEqual(len(ext_reads), 2)
                self.assertTrue(all('"scene_id"' not in snippet and '"reviewed"' not in snippet for snippet in ext_reads))

                # Repeated thumbnail resolutions hit manifest cache (0 manifest parses, 0 annotation parses)
                ext_reads.clear()
                img_path_2 = resolve_scene_image_path("denver_case_4", "t1", config=cfg, manifest_cache=cache)
                self.assertEqual(img_path_2, labels_root / "denver_case_4" / "t1.png")
                self.assertEqual(len(ext_reads), 0)

            # Missing file must be detected immediately even when manifest cache is warm
            listing_before = list_scenes("external_all", config=cfg, manifest_cache=cache)
            entry_before = next(s for s in listing_before["scenes"] if s["id"] == "denver_case_4")
            self.assertTrue(entry_before["ready"])

            (labels_root / "denver_case_4" / "t2.png").unlink()
            listing_after = list_scenes("external_all", config=cfg, manifest_cache=cache)
            entry_after = next(s for s in listing_after["scenes"] if s["id"] == "denver_case_4")
            self.assertFalse(entry_after["ready"])

            # Manifest content/mtime change invalidates cache immediately
            s25_scenes[4]["display_name_tr"] = "Denver 4 Updated"
            s25_manifest.write_text(json.dumps({"scenes": s25_scenes}), encoding="utf-8")
            listing_updated = list_scenes("external_all", config=cfg, manifest_cache=cache)
            entry_updated = next(s for s in listing_updated["scenes"] if s["id"] == "denver_case_4")
            self.assertEqual(entry_updated["display_name_tr"], "Denver 4 Updated")

    def test_compare_method_ids_match_frontend_order(self):
        from change_detection.constants import COMPARE_METHOD_IDS
        from change_detection.paths import REPO_ROOT

        studio_state = (REPO_ROOT / "studio" / "frontend" / "src" / "utils" / "studioState.ts").read_text(
            encoding="utf-8"
        )
        match = re.search(
            r"export const COMPARE_METHOD_ORDER\b[^=]*=\s*\[([^\]]+)\]",
            studio_state,
        )
        self.assertIsNotNone(match, "COMPARE_METHOD_ORDER not found in studioState.ts")
        frontend_ids = tuple(re.findall(r'"([^"]+)"', match.group(1)))
        self.assertEqual(COMPARE_METHOD_IDS, frontend_ids)


if __name__ == "__main__":
    unittest.main()
