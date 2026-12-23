"""Tests for Stage 2.5B-2 polygon GeoJSON, lossless rasterization, 6-panel review packs, and gallery."""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from change_detection.scenes import labeling as s25l
from change_detection.scenes import stage25b_loss_eval as s25b
from change_detection.scenes import tinycd_loss_masks as tlm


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

    def test_rfc7946_winding_and_geometry_pixel_consistency_checks(self):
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
                            [[10, 10], [18, 10], [18, 18], [10, 18], [10, 10]],
                        ],
                    }
                ],
            )
            # Start-vertex rotation on WGS84 ring still represents identical geometry
            rotated = copy.deepcopy(fc)
            outer = rotated["features"][0]["geometry"]["coordinates"][0][:-1]
            rot = outer[2:] + outer[:2]
            rotated["features"][0]["geometry"]["coordinates"][0] = rot + [rot[0]]
            self.assertEqual(
                s25l.validate_polygons_geojson(rotated, 64, 64, check_rfc7946=True),
                [],
            )

            # Reversed outer winding violates RFC 7946 and normalize_geojson_rfc7946 repairs it
            bad_winding = copy.deepcopy(fc)
            bad_winding["features"][0]["geometry"]["coordinates"][0] = list(
                reversed(bad_winding["features"][0]["geometry"]["coordinates"][0])
            )
            errs_wind = s25l.validate_polygons_geojson(bad_winding, 64, 64, check_rfc7946=True)
            self.assertTrue(any("counter-clockwise" in e for e in errs_wind), errs_wind)
            fixed, changed = s25l.normalize_geojson_rfc7946(bad_winding)
            self.assertTrue(changed)
            self.assertEqual(s25l.validate_polygons_geojson(fixed, 64, 64, check_rfc7946=True), [])
            np.testing.assert_array_equal(
                s25l.rasterize_polygons(fc, 64, 64),
                s25l.rasterize_polygons(fixed, 64, 64),
            )

            # Contradiction between WGS84 geometry and pixel_rings must NEVER be silently ignored
            contradict = copy.deepcopy(fc)
            contradict["features"][0]["geometry"]["coordinates"][0][0][0] += 0.0005
            contradict["features"][0]["geometry"]["coordinates"][0][-1][0] += 0.0005
            errs_contra = s25l.validate_polygons_geojson(contradict, 64, 64, check_rfc7946=False)
            self.assertTrue(any("geometry vs pixel_rings mismatch" in e for e in errs_contra), errs_contra)

    def test_portable_package_round_trip_all_nine_scenes_into_clean_temp_dir(self):
        pkg_root = s25l.DEFAULT_ANNOTATION_PACKAGE_ROOT
        self.assertTrue(pkg_root.is_dir(), "Tracked data/annotations/naip package must exist")
        manifest = json.loads(s25b.DEFAULT_EVAL_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["scenes"]), 9)

        verified = s25l.verify_annotation_package(
            package_root=pkg_root, manifest_path=s25b.DEFAULT_EVAL_MANIFEST
        )
        self.assertEqual(len(verified), 9)

        with tempfile.TemporaryDirectory() as tmp:
            clean_labels = Path(tmp) / "labels"
            first = s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=clean_labels,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
            )
            self.assertEqual(len(first), 9)
            self.assertFalse((clean_labels / "freeze.json").exists())

            for entry in manifest["scenes"]:
                sid = entry["id"]
                info = first[sid]
                self.assertEqual(info["status"], "restored")
                self.assertTrue(info["png_byte_identical"])
                self.assertTrue(info["decoded_pixel_identical"])
                self.assertEqual(info["rerasterized_pixel_diffs"], 0)

                dst_dir = clean_labels / sid
                gj = json.loads((dst_dir / "polygons.geojson").read_text(encoding="utf-8"))
                mask = tlm.read_mask(dst_dir / "label.png", (0, 1, 2, 255))
                self.assertEqual(mask.shape, (int(entry["height"]), int(entry["width"])))
                reraster = s25l.rasterize_polygons(gj, int(entry["width"]), int(entry["height"]))
                np.testing.assert_array_equal(mask, reraster)
                meta = json.loads((dst_dir / "metadata.json").read_text(encoding="utf-8"))
                self.assertIs(meta["reviewed"], False)
                self.assertEqual(meta["files"]["label"]["sha256"], info["label_sha256"])

            # Second restore into the same directory must be a strict no-op
            second = s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=clean_labels,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
            )
            self.assertTrue(all(v["status"] == "up_to_date" for v in second.values()), second)

    def test_restore_protects_diverging_local_files_and_rejects_corrupt_package(self):
        pkg_root = s25l.DEFAULT_ANNOTATION_PACKAGE_ROOT
        sid = "chicago_roseland_lasalle_loss"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels_root = tmp_path / "labels"
            s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=labels_root,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                scene_ids=[sid],
            )
            # Mutate local label.png: restore must report conflict and NOT overwrite
            dst_label = labels_root / sid / "label.png"
            mutated = tlm.read_mask(dst_label, (0, 1, 2, 255)).copy()
            mutated[0, 0] = 1 if mutated[0, 0] == 0 else 0
            Image.fromarray(mutated, mode="L").save(dst_label, format="PNG", compress_level=6)
            mutated_bytes = dst_label.read_bytes()

            conflict_res = s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=labels_root,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                scene_ids=[sid],
            )
            self.assertEqual(conflict_res[sid]["status"], "conflict")
            self.assertEqual(conflict_res[sid]["conflicts"][0]["differing_pixels"], 1)
            self.assertEqual(dst_label.read_bytes(), mutated_bytes)

            # Tamper with a temporary copy of the package: restore must fail before writing anything
            bad_pkg = tmp_path / "bad_pkg"
            shutil.copytree(pkg_root / sid, bad_pkg / sid)
            (bad_pkg / sid / "label.png").write_bytes(mutated_bytes)
            fresh_target = tmp_path / "fresh_target"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                s25l.restore_annotations_from_package(
                    package_root=bad_pkg,
                    labels_root=fresh_target,
                    manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                    scene_ids=[sid],
                )
            self.assertFalse((fresh_target / sid / "label.png").exists())

    def test_image_prep_metadata_preserves_existing_annotation_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, meta = _make_fake_scene_dir(Path(tmp))
            existing = {
                **meta,
                "labeling_status": "agent_labeled_awaiting_human_review",
                "labeling_method": "pixel_level_roof_polygons",
                "labeler": "swarm-labeler",
                "qa_auditor": "swarm-qa",
                "qa_status": "qa_passed_awaiting_human_review",
                "labeled_counts": {"lost_buildings": 3, "new_buildings": 0, "uncertain_regions": 0, "total_polygons": 3},
                "label_pixel_summary": {"total_pixels": 4096, "evaluable_pixels": 4096},
                "files": {
                    **meta["files"],
                    "label": {"path": "runs/stage25/labels/demo_scene/label.png", "sha256": "a" * 64},
                    "polygons": {"path": "runs/stage25/labels/demo_scene/polygons.geojson", "sha256": "b" * 64},
                },
            }
            updated = s25b.build_scene_metadata(
                meta, t1_sha="1" * 64, t2_sha="2" * 64, existing_meta=existing
            )
            self.assertEqual(updated["files"]["t1"]["sha256"], "1" * 64)
            self.assertEqual(updated["files"]["t2"]["sha256"], "2" * 64)
            self.assertEqual(updated["files"]["label"]["sha256"], "a" * 64)
            self.assertEqual(updated["files"]["polygons"]["sha256"], "b" * 64)
            self.assertEqual(updated["labeler"], "swarm-labeler")
            self.assertEqual(updated["qa_auditor"], "swarm-qa")
            self.assertIs(updated["reviewed"], False)

            # Preserves local human approval (reviewed=True), reviewer, and qa_notes
            approved = {
                **existing,
                "reviewed": True,
                "reviewer": "alper_human",
                "qa_notes": "Verified locally.",
            }
            updated_approved = s25b.build_scene_metadata(
                meta, t1_sha="1" * 64, t2_sha="2" * 64, existing_meta=approved
            )
            self.assertIs(updated_approved["reviewed"], True)
            self.assertEqual(updated_approved["reviewer"], "alper_human")
            self.assertEqual(updated_approved["qa_notes"], "Verified locally.")

    def test_restore_preserves_local_review_decisions_and_guards_corrupt_metadata(self):
        pkg_root = s25l.DEFAULT_ANNOTATION_PACKAGE_ROOT
        sid = "chicago_roseland_lasalle_loss"
        manifest = json.loads(s25b.DEFAULT_EVAL_MANIFEST.read_text(encoding="utf-8"))
        entry = [s for s in manifest["scenes"] if s["id"] == sid][0]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels_root = tmp_path / "labels"

            # 1) Unlabeled imagery-prep metadata is safely filled (not a conflict)
            scene_dir = labels_root / sid
            scene_dir.mkdir(parents=True)
            unlabeled_meta = copy.deepcopy(entry)
            (scene_dir / "metadata.json").write_text(
                json.dumps(unlabeled_meta, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            first = s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=labels_root,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                scene_ids=[sid],
            )
            self.assertEqual(first[sid]["status"], "restored")
            filled_meta = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(filled_meta["files"]["t1"]["sha256"], entry["files"]["t1"]["sha256"])
            self.assertEqual(filled_meta["files"]["label"]["sha256"], first[sid]["label_sha256"])
            second = s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=labels_root,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                scene_ids=[sid],
            )
            self.assertEqual(second[sid]["status"], "up_to_date")

            # 2) Local review changes with identical PNG/GeoJSON -> explicit conflict, preserved untouched
            local_meta = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
            local_meta["reviewed"] = True
            local_meta["reviewer"] = "alper_human"
            local_meta["qa_notes"] = "Human verified local review note."
            meta_bytes = (json.dumps(local_meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            (scene_dir / "metadata.json").write_bytes(meta_bytes)

            conflict_res = s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=labels_root,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                scene_ids=[sid],
            )
            self.assertEqual(conflict_res[sid]["status"], "conflict")
            self.assertEqual(
                set(conflict_res[sid]["conflict_fields"]),
                {"reviewed", "reviewer", "qa_notes"},
            )
            self.assertEqual((scene_dir / "metadata.json").read_bytes(), meta_bytes)

            # 3) Missing mask + corrupt metadata.json -> conflict and ZERO files written
            corrupt_root = tmp_path / "corrupt_labels"
            corrupt_dir = corrupt_root / sid
            corrupt_dir.mkdir(parents=True)
            (corrupt_dir / "metadata.json").write_text("{corrupt-json", encoding="utf-8")
            corrupt_res = s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=corrupt_root,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                scene_ids=[sid],
            )
            self.assertEqual(corrupt_res[sid]["status"], "conflict")
            self.assertFalse((corrupt_dir / "label.png").exists())
            self.assertFalse((corrupt_dir / "polygons.geojson").exists())
            self.assertEqual((corrupt_dir / "metadata.json").read_text(encoding="utf-8"), "{corrupt-json")

            # 4) Missing mask + invalid field type (reviewed="yes") -> conflict and ZERO files written
            badtype_root = tmp_path / "badtype_labels"
            badtype_dir = badtype_root / sid
            badtype_dir.mkdir(parents=True)
            (badtype_dir / "metadata.json").write_text('{"reviewed": "yes"}\n', encoding="utf-8")
            badtype_res = s25l.restore_annotations_from_package(
                package_root=pkg_root,
                labels_root=badtype_root,
                manifest_path=s25b.DEFAULT_EVAL_MANIFEST,
                scene_ids=[sid],
            )
            self.assertEqual(badtype_res[sid]["status"], "conflict")
            self.assertIn("reviewed", badtype_res[sid]["conflict_fields"])
            self.assertFalse((badtype_dir / "label.png").exists())

            # 5) prepare_loss_eval_scenes refuses to wipe corrupt existing metadata.json
            from change_detection.scenes import prepare_custom_scenes as pcs

            prep_root = tmp_path / "prep_corrupt"
            prep_dir = prep_root / "safe_scene"
            prep_dir.mkdir(parents=True)
            (prep_dir / "metadata.json").write_text("{broken", encoding="utf-8")
            img_a = np.full((64, 64, 3), 50, dtype=np.uint8)
            img_b = np.full((64, 64, 3), 120, dtype=np.uint8)
            tiny_scene = copy.deepcopy(entry)
            tiny_scene["id"] = "safe_scene"
            tiny_scene["width"] = 64
            tiny_scene["height"] = 64
            tiny_scene["files"]["t1"]["sha256"] = ""
            tiny_scene["files"]["t2"]["sha256"] = ""
            mpath = tmp_path / "prep_manifest.json"
            mpath.write_text(json.dumps({"scenes": [tiny_scene]}), encoding="utf-8")
            with (
                mock.patch.object(pcs, "_fetch_naip_sas_token", return_value="sig=fake"),
                mock.patch.object(
                    pcs,
                    "_read_aligned_cog_rgb",
                    side_effect=[(img_a, {"is_tiled": True}), (img_b, {"is_tiled": True})],
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
                    s25b.prepare_loss_eval_scenes(
                        manifest_path=mpath, labels_root=prep_root, force=True
                    )
            self.assertEqual((prep_dir / "metadata.json").read_text(encoding="utf-8"), "{broken")
            self.assertFalse((prep_dir / "t1.png").exists())


if __name__ == "__main__":
    unittest.main()
