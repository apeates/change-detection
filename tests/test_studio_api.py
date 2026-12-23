"""Offline contract tests and real-model integration tests for the local Studio FastAPI backend."""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from change_detection.data import levir_data
from change_detection.scenes import stage25b_loss_eval as s25b
from change_detection.inference import tinycd as td


REPO_ROOT = Path(__file__).resolve().parent.parent
STUDIO_DEPS = REPO_ROOT / "artifacts" / "studio" / "deps"
if STUDIO_DEPS.is_dir() and str(STUDIO_DEPS) not in sys.path:
    sys.path.insert(0, str(STUDIO_DEPS))


def _fastapi_available() -> bool:
    try:
        import fastapi  # noqa: F401
        import httpx  # noqa: F401
        import multipart  # noqa: F401
        return True
    except ImportError:
        return False


def _real_models_and_featured_ready() -> bool:
    src_root = td.ARTIFACTS / f"tinycd-{td.UPSTREAM_COMMIT}"
    ckpt_ok = (td.ARTIFACTS / td.CHECKPOINT_NAME).is_file()
    siam_ok = td.SIAMESE_CHECKPOINT.is_file()
    srcs_ok = all((src_root / name).is_file() for name in td.MODEL_SOURCE_HASHES)
    val_ok = (levir_data.DEFAULT_DATA_ROOT / "val" / "A" / "val_56.png").is_file()
    scenes = {s["id"]: s for s in s25b.load_external_demo_scenes()}
    featured_ids = (
        "irvine_great_park_construction",
        "atlanta_forest_cove_med_loss",
        "denver_sun_valley_mixed",
        "richmond_creighton_court_large_loss",
        "norfolk_tidewater_gardens_large_loss",
    )
    feat_ok = all(
        sid in scenes
        and Path(scenes[sid]["t1_path"]).is_file()
        and Path(scenes[sid]["t2_path"]).is_file()
        for sid in featured_ids
    )
    return ckpt_ok and siam_ok and srcs_ok and val_ok and feat_ok


class _CountingTinyModel(torch.nn.Module):
    """Fast deterministic synthetic TinyCD-like model that counts forward batches."""

    def __init__(self, *, return_zero: bool = False):
        super().__init__()
        self.calls = 0
        self.return_zero = return_zero

    def forward(self, before, after):
        self.calls += 1
        if self.return_zero:
            return torch.zeros((before.shape[0], 1, before.shape[2], before.shape[3]), dtype=torch.float32)
        diff = (before[:, 0:1] - after[:, 0:1]).abs()
        return (diff > 0.5).to(torch.float32) * 0.9


class _CountingSiameseModel(torch.nn.Module):
    """Fast deterministic synthetic Siamese-like model returning logits."""

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.architecture = "siamese_unet"

    def forward(self, inputs):
        self.calls += 1
        before = inputs[:, 0:1]
        after = inputs[:, 3:4]
        diff = (before - after).abs()
        return torch.where(diff > 0.2, torch.tensor(2.0), torch.tensor(-2.0))


def _encode_image(arr: np.ndarray, fmt: str = "PNG", mode: str = "RGB") -> bytes:
    buf = BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format=fmt)
    return buf.getvalue()


@unittest.skipUnless(_fastapi_available(), "FastAPI/HTTPX/python-multipart deps not available")
class StudioAPIContractTests(unittest.TestCase):
    def _build_temp_catalog(self, tmp_path: Path):
        custom_root = tmp_path / "custom"
        labels_root = tmp_path / "labels"
        pkg_root = tmp_path / "pkg"
        levir_root = tmp_path / "levir"

        rgb_a = np.full((64, 64, 3), 25, dtype=np.uint8)
        rgb_a[6:26, 6:26, 0] = 230
        rgb_b = np.full((64, 64, 3), 40, dtype=np.uint8)

        lbl_full = np.zeros((64, 64), dtype=np.uint8)
        lbl_full[6:26, 6:26] = 1
        lbl_full[50:58, 50:58] = 255

        lbl_all255 = np.full((64, 64), 255, dtype=np.uint8)

        # Label-free custom scene (Irvine)
        irv_dir = custom_root / "irvine_great_park_construction"
        irv_dir.mkdir(parents=True)
        Image.fromarray(rgb_a, mode="RGB").save(irv_dir / "t1.png")
        Image.fromarray(rgb_b, mode="RGB").save(irv_dir / "t2.png")
        custom_manifest = {
            "scenes": [
                {
                    "id": "irvine_great_park_construction",
                    "display_name_tr": "Irvine, Kaliforniya (Great Park)",
                    "city": "Irvine",
                    "state": "California",
                    "change_type": "new_building_construction",
                    "short_note_tr": "Yeni konut yapılaşması",
                    "t1_date": "2016-06-02",
                    "t2_date": "2020-04-24",
                    "provider": "USDA NAIP",
                    "license": "Public Domain",
                    "license_url": "https://example.invalid",
                    "target_resolution_m": 0.6,
                    "ground_extent_m": [38.4, 38.4],
                    "width": 64,
                    "height": 64,
                    "crs": "EPSG:26911",
                }
            ]
        }
        custom_manifest_path = tmp_path / "custom_scenes.json"
        custom_manifest_path.write_text(json.dumps(custom_manifest), encoding="utf-8")

        def _add_s25b(sid, mask_arr, *, coverage="full_frame", tamper_pkg_sha=False, omit_pkg=False):
            sdir = labels_root / sid
            sdir.mkdir(parents=True)
            Image.fromarray(rgb_a, mode="RGB").save(sdir / "t1.png")
            Image.fromarray(rgb_b, mode="RGB").save(sdir / "t2.png")
            Image.fromarray(mask_arr, mode="L").save(sdir / "label.png")
            real_sha = hashlib.sha256((sdir / "label.png").read_bytes()).hexdigest()
            pkg_sha = ("0" * 64) if tamper_pkg_sha else real_sha
            (sdir / "metadata.json").write_text(
                json.dumps({"id": sid, "reviewed": False, "files": {"label": {"sha256": pkg_sha}}}),
                encoding="utf-8",
            )
            if not omit_pkg:
                pdir = pkg_root / sid
                pdir.mkdir(parents=True)
                ann = {
                    "scene_id": sid,
                    "width": 64,
                    "height": 64,
                    "reviewed": False,
                    "demo_usage": {"reference_coverage": coverage},
                    "files": {"label": {"sha256": pkg_sha}},
                }
                (pdir / "annotation.json").write_text(json.dumps(ann), encoding="utf-8")
            return {
                "id": sid,
                "display_name_tr": f"Scene {sid}",
                "city": "City",
                "state": "ST",
                "scenario_bucket": "medium_loss",
                "t1_date": "2020-07-01",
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
                "demo_catalog": {
                    "included": True,
                    "category_tr": "Orta ve büyük ölçekli yıkım",
                    "reference_coverage": coverage,
                },
            }

        s25_entries = [
            _add_s25b("atlanta_forest_cove_med_loss", lbl_full, coverage="full_frame"),
            _add_s25b("denver_sun_valley_mixed", lbl_full, coverage="partial"),
            _add_s25b("richmond_creighton_court_large_loss", lbl_all255, coverage="full_frame"),
            _add_s25b("norfolk_tidewater_gardens_large_loss", lbl_full, coverage="full_frame", tamper_pkg_sha=True),
            _add_s25b("chicago_missing_pkg", lbl_full, coverage="full_frame", omit_pkg=True),
        ]
        s25_manifest_path = tmp_path / "stage25b.json"
        s25_manifest_path.write_text(json.dumps({"scenes": s25_entries}), encoding="utf-8")

        # One synthetic LEVIR val scene (val_56)
        for sub in ("A", "B", "label"):
            (levir_root / "val" / sub).mkdir(parents=True)
        Image.fromarray(rgb_a, mode="RGB").save(levir_root / "val" / "A" / "val_56.png")
        Image.fromarray(rgb_b, mode="RGB").save(levir_root / "val" / "B" / "val_56.png")
        Image.fromarray((lbl_full == 1).astype(np.uint8) * 255, mode="L").save(
            levir_root / "val" / "label" / "val_56.png"
        )

        from studio.backend.scenes import SceneCatalogConfig

        return SceneCatalogConfig(
            custom_manifest_path=custom_manifest_path,
            custom_root=custom_root,
            stage25b_manifest_path=s25_manifest_path,
            labels_root=labels_root,
            annotation_package_root=pkg_root,
            levir_data_root=levir_root,
        )

    def test_health_scenes_benchmark_and_error_hygiene(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)

            # Unavailable model -> honest 503 without running inference
            rt_down = StudioRuntime(
                catalog_config=cfg,
                checkpoint_path=tmp_path / "missing_ckpt.pt",
                siamese_checkpoint_path=tmp_path / "missing_siam.pt",
            )
            client_down = TestClient(create_app(rt_down))
            r_down = client_down.get("/api/health")
            self.assertEqual(r_down.status_code, 503)
            self.assertFalse(r_down.json()["ready"])
            self.assertNotIn(str(tmp_path), r_down.text)

            # Predict with missing model -> clean 503, no path leak
            r_fail = client_down.post("/api/predict", json={"scene_id": "atlanta_forest_cove_med_loss"})
            self.assertEqual(r_fail.status_code, 503)
            self.assertEqual(r_fail.json()["error"]["code"], "model_unavailable")
            self.assertNotIn(str(tmp_path), r_fail.text)

            # Ready runtime
            tiny = _CountingTinyModel()
            rt = StudioRuntime(
                catalog_config=cfg,
                tinycd_loader=lambda: (tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}),
                health_probe=lambda: {"status": "ok", "ready": True, "model": {"role": "default_temporal_swap"}},
            )
            client = TestClient(create_app(rt))
            self.assertEqual(client.get("/api/health").status_code, 200)
            self.assertEqual(tiny.calls, 0)

            # Featured 5 scenes in exact order
            r_feat = client.get("/api/scenes")
            self.assertEqual(r_feat.status_code, 200)
            feat = r_feat.json()
            self.assertEqual(feat["count"], 5)
            self.assertEqual(
                [s["id"] for s in feat["scenes"]],
                [
                    "irvine_great_park_construction",
                    "atlanta_forest_cove_med_loss",
                    "denver_sun_valley_mixed",
                    "richmond_creighton_court_large_loss",
                    "norfolk_tidewater_gardens_large_loss",
                ],
            )
            self.assertNotIn(str(tmp_path), r_feat.text)

            # LEVIR val group + invalid group
            r_val = client.get("/api/scenes?group=levir_val")
            self.assertEqual(r_val.status_code, 200)
            self.assertEqual([s["id"] for s in r_val.json()["scenes"]], ["val_56"])
            self.assertEqual(client.get("/api/scenes?group=test").status_code, 400)

            # Scene images: valid t1/t2, invalid date, unknown & traversal IDs
            r_t1 = client.get("/api/scenes/atlanta_forest_cove_med_loss/images/t1")
            self.assertEqual(r_t1.status_code, 200)
            self.assertEqual(r_t1.headers["content-type"], "image/png")
            with Image.open(BytesIO(r_t1.content)) as im:
                self.assertEqual(im.size, (64, 64))
            self.assertEqual(client.get("/api/scenes/atlanta_forest_cove_med_loss/images/t3").status_code, 400)
            self.assertEqual(client.get("/api/scenes/test_1/images/t1").status_code, 404)
            self.assertEqual(client.get("/api/scenes/unknown_scene/images/t1").status_code, 404)

            # Archived benchmark endpoint (never reads LEVIR test data)
            r_bench = client.get("/api/benchmark")
            self.assertEqual(r_bench.status_code, 200)
            b = r_bench.json()
            self.assertEqual(b["official_pairs"], 128)
            self.assertEqual(f"{b['active_model']['official']['metrics']['F1'] * 100:.2f}", "90.42")
            self.assertEqual(f"{b['active_model']['official']['metrics']['IoU'] * 100:.2f}", "82.51")
            self.assertEqual(f"{b['legacy_model']['official']['metrics']['F1'] * 100:.2f}", "90.47")

    def test_predict_layers_compare_export_no_rerun_and_bounded_eviction(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)
            tiny = _CountingTinyModel()
            siam = _CountingSiameseModel()
            tiny_loads = []
            siam_loads = []

            def _load_tiny():
                tiny_loads.append(1)
                return tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}

            def _load_siam(_path):
                siam_loads.append(1)
                return siam

            rt = StudioRuntime(
                catalog_config=cfg,
                tinycd_loader=_load_tiny,
                siamese_loader=_load_siam,
                max_results=2,
                result_ttl_seconds=300.0,
            )
            client = TestClient(create_app(rt))

            # 1) Labeled full-frame scene (Atlanta)
            r_pred = client.post("/api/predict", json={"scene_id": "atlanta_forest_cove_med_loss"})
            self.assertEqual(r_pred.status_code, 200)
            data = r_pred.json()
            rid = data["result_id"]
            self.assertEqual(tiny.calls, 1)
            self.assertEqual(len(siam_loads), 0)
            self.assertEqual(data["reference"]["status"], "verified")
            self.assertEqual(data["reference"]["scoring_state"], "has_change")
            self.assertFalse(data["reference"]["reviewed"])
            self.assertFalse(data["reference"]["is_official_benchmark"])
            self.assertEqual(data["reference"]["counts"]["excluded_pixels"], 64)
            self.assertIsNotNone(data["reference"]["metrics"]["F1"])

            # Layers with different alpha must NOT re-run TinyCD!
            for layer in ("prediction", "probability", "reference", "error"):
                r_lay = client.get(f"/api/results/{rid}/layers/{layer}?alpha=0.70")
                self.assertEqual(r_lay.status_code, 200, layer)
                with Image.open(BytesIO(r_lay.content)) as im:
                    self.assertEqual(im.mode, "RGB")
            self.assertEqual(client.get(f"/api/results/{rid}/layers/prediction?alpha=0.35").status_code, 200)
            self.assertEqual(client.get(f"/api/results/{rid}/layers/prediction?alpha=1.50").status_code, 400)
            self.assertEqual(tiny.calls, 1)
            self.assertEqual(len(siam_loads), 0)

            # Compare loads Siamese ONCE and never re-runs TinyCD!
            r_cmp1 = client.post(f"/api/results/{rid}/compare")
            self.assertEqual(r_cmp1.status_code, 200)
            cmp_methods = {m["id"]: m for m in r_cmp1.json()["methods"]}
            self.assertEqual(set(cmp_methods.keys()), {"pixel_diff", "siamese_unet", "tinycd"})
            self.assertEqual(cmp_methods["siamese_unet"]["status"], "ready")
            self.assertEqual(tiny.calls, 1)
            self.assertEqual(len(siam_loads), 1)
            self.assertEqual(siam.calls, 1)

            # Second compare uses cached comparison without re-running either model
            self.assertEqual(client.post(f"/api/results/{rid}/compare").status_code, 200)
            self.assertEqual(tiny.calls, 1)
            self.assertEqual(siam.calls, 1)

            # Comparison method layers + single comparison.png download
            for layer in ("pixel_diff_prediction", "pixel_diff_error", "siamese_prediction", "siamese_error"):
                self.assertEqual(client.get(f"/api/results/{rid}/layers/{layer}").status_code, 200, layer)
            r_png = client.get(f"/api/results/{rid}/comparison.png")
            self.assertEqual(r_png.status_code, 200)
            self.assertIn("attachment;", r_png.headers["content-disposition"])
            with Image.open(BytesIO(r_png.content)) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.size[0], 64 * 3)
            self.assertEqual(tiny.calls, 1)

            # 2) Partial coverage (Denver), all-255 (Richmond), corrupt hash (Norfolk), missing pkg (Chicago)
            r_part = client.post("/api/predict", json={"scene_id": "denver_sun_valley_mixed"}).json()
            self.assertEqual(r_part["reference"]["scoring_state"], "partial_or_unknown")
            self.assertIsNone(r_part["reference"]["counts"]["fp"])
            self.assertIsNone(r_part["reference"]["metrics"]["F1"])
            self.assertIsNotNone(r_part["reference"]["metrics"]["Recall"])

            # Now max_results=2 holds Denver & Atlanta; adding Richmond evicts Atlanta -> 410 Gone!
            r_255 = client.post("/api/predict", json={"scene_id": "richmond_creighton_court_large_loss"}).json()
            self.assertEqual(r_255["reference"]["status"], "verified_all_excluded")
            self.assertEqual(r_255["reference"]["scoring_state"], "all_excluded")
            self.assertTrue(all(v is None for v in r_255["reference"]["metrics"].values()))

            # Atlanta was evicted -> 410 Gone (never redirects to another scene); bogus ID -> 404
            self.assertEqual(client.get(f"/api/results/{rid}/layers/prediction").status_code, 410)
            self.assertEqual(client.get("/api/results/nonexistent_id/layers/prediction").status_code, 404)

            # Corrupt hash (Norfolk): prediction still works, reference disabled, error layer 404, no path leak
            r_bad = client.post("/api/predict", json={"scene_id": "norfolk_tidewater_gardens_large_loss"})
            self.assertEqual(r_bad.status_code, 200)
            bad_d = r_bad.json()
            self.assertEqual(bad_d["reference"]["status"], "reference_hash_mismatch")
            self.assertFalse(bad_d["reference"]["available"])
            self.assertIsNone(bad_d["reference"]["metrics"])
            self.assertNotIn(str(tmp_path), r_bad.text)
            self.assertEqual(client.get(f"/api/results/{bad_d['result_id']}/layers/error").status_code, 404)
            self.assertEqual(client.get(f"/api/results/{bad_d['result_id']}/comparison.png").status_code, 200)

            # Missing package (Chicago): prediction still works, reference_package_missing
            r_mpkg = client.post("/api/predict", json={"scene_id": "chicago_missing_pkg"}).json()
            self.assertEqual(r_mpkg["reference"]["status"], "reference_package_missing")
            self.assertFalse(r_mpkg["reference"]["available"])

    def test_compare_missing_siamese_keeps_other_methods_and_hides_paths(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)
            tiny = _CountingTinyModel()
            missing_siam = tmp_path / "no_such_siamese.pt"
            rt = StudioRuntime(
                catalog_config=cfg,
                siamese_checkpoint_path=missing_siam,
                tinycd_loader=lambda: (tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}),
            )
            client = TestClient(create_app(rt))
            rid = client.post("/api/predict", json={"scene_id": "irvine_great_park_construction"}).json()["result_id"]
            r_cmp = client.post(f"/api/results/{rid}/compare")
            self.assertEqual(r_cmp.status_code, 200)
            self.assertNotIn(str(tmp_path), r_cmp.text)
            methods = {m["id"]: m for m in r_cmp.json()["methods"]}
            self.assertEqual(methods["pixel_diff"]["status"], "ready")
            self.assertEqual(methods["tinycd"]["status"], "ready")
            self.assertEqual(methods["siamese_unet"]["status"], "missing")
            self.assertIsNotNone(methods["siamese_unet"]["unavailable_reason"])
            self.assertEqual(client.get(f"/api/results/{rid}/layers/siamese_prediction").status_code, 404)

    def test_upload_validation_and_label_free_flow(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime
        from studio.backend.uploads import MAX_UPLOAD_FILE_BYTES

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)
            tiny = _CountingTinyModel()
            siam = _CountingSiameseModel()
            rt = StudioRuntime(
                catalog_config=cfg,
                tinycd_loader=lambda: (tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}),
                siamese_loader=lambda _p: siam,
            )
            client = TestClient(create_app(rt))

            a = np.full((64, 64, 3), 20, dtype=np.uint8)
            a[8:28, 8:28, 0] = 225
            b = np.full((64, 64, 3), 35, dtype=np.uint8)
            png_a = _encode_image(a, "PNG")
            jpg_b = _encode_image(b, "JPEG")

            # Invalid uploads MUST fail with 400/413 BEFORE model runs!
            # 1) Mismatched dimensions
            png_big = _encode_image(np.zeros((80, 64, 3), dtype=np.uint8), "PNG")
            r_mm = client.post("/api/predict/upload", files={"t1": ("a.png", png_a), "t2": ("b.png", png_big)})
            self.assertEqual(r_mm.status_code, 400)
            self.assertEqual(r_mm.json()["error"]["code"], "upload_size_mismatch")

            # 2) Below 64 px and above 2048 px
            png_small = _encode_image(np.zeros((32, 32, 3), dtype=np.uint8), "PNG")
            self.assertEqual(
                client.post("/api/predict/upload", files={"t1": ("a.png", png_small), "t2": ("b.png", png_small)}).status_code,
                400,
            )
            png_huge = _encode_image(np.zeros((64, 2050, 3), dtype=np.uint8), "PNG")
            self.assertEqual(
                client.post("/api/predict/upload", files={"t1": ("a.png", png_huge), "t2": ("b.png", png_huge)}).status_code,
                400,
            )

            # 3) Corrupt bytes disguised as .png
            self.assertEqual(
                client.post("/api/predict/upload", files={"t1": ("fake.png", b"not-an-image"), "t2": ("b.jpg", jpg_b)}).status_code,
                400,
            )

            # 4) Grayscale (1-channel) rejected
            gray_png = _encode_image(np.zeros((64, 64), dtype=np.uint8), "PNG", mode="L")
            self.assertEqual(
                client.post("/api/predict/upload", files={"t1": ("g.png", gray_png), "t2": ("g2.png", gray_png)}).status_code,
                400,
            )

            # 5) Animated GIF / APNG rejected
            gif_buf = BytesIO()
            f1 = Image.fromarray(a, mode="RGB")
            f2 = Image.fromarray(b, mode="RGB")
            f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2])
            self.assertEqual(
                client.post("/api/predict/upload", files={"t1": ("a.gif", gif_buf.getvalue()), "t2": ("b.jpg", jpg_b)}).status_code,
                400,
            )

            # 6) Oversized file -> 413
            oversized = b"\x00" * (MAX_UPLOAD_FILE_BYTES + 1024)
            self.assertEqual(
                client.post("/api/predict/upload", files={"t1": ("huge.png", oversized), "t2": ("b.jpg", jpg_b)}).status_code,
                413,
            )

            # Model must NEVER have been invoked for any invalid upload!
            self.assertEqual(tiny.calls, 0)

            # Valid upload (PNG + JPEG, boundary 64x64, tricky filename ignored)
            r_ok = client.post(
                "/api/predict/upload",
                files={"t1": ("../../evil.png", png_a), "t2": ("after.jpg", jpg_b)},
                data={"title": "Şantiye Alanı"},
            )
            self.assertEqual(r_ok.status_code, 200)
            up = r_ok.json()
            self.assertEqual(tiny.calls, 1)
            self.assertEqual(up["source_kind"], "upload")
            self.assertEqual(up["title"], "Şantiye Alanı")
            self.assertEqual(up["before_title"], "Yüklenen T1 (Önce)")
            self.assertEqual(up["after_title"], "Yüklenen T2 (Sonra)")
            self.assertEqual(up["reference"]["status"], "none")
            self.assertFalse(up["reference"]["available"])
            self.assertIsNone(up["reference"]["metrics"])
            self.assertNotIn("error", up["layers"])

            # Single comparison.png works without reference and never re-runs TinyCD
            r_png = client.get(up["comparison_download_url"])
            self.assertEqual(r_png.status_code, 200)
            with Image.open(BytesIO(r_png.content)) as im:
                self.assertEqual(im.mode, "RGB")
            self.assertEqual(tiny.calls, 1)

            # Undefined zero-pred precision check through API (Precision=null, F1=0.0, valid JSON)
            zero_tiny = _CountingTinyModel(return_zero=True)
            rt_z = StudioRuntime(
                catalog_config=cfg,
                tinycd_loader=lambda: (zero_tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}),
            )
            c_z = TestClient(create_app(rt_z))
            rz = c_z.post("/api/predict", json={"scene_id": "atlanta_forest_cove_med_loss"}).json()
            self.assertIsNone(rz["reference"]["metrics"]["Precision"])
            self.assertEqual(rz["reference"]["metrics"]["Recall"], 0.0)
            self.assertEqual(rz["reference"]["metrics"]["F1"], 0.0)
            self.assertEqual(rz["reference"]["metrics"]["IoU"], 0.0)

    def test_concurrent_model_load_and_isolated_scene_results(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)
            loads = []
            tiny = _CountingTinyModel()

            def _slow_loader():
                time.sleep(0.05)
                loads.append(1)
                return tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}

            rt = StudioRuntime(catalog_config=cfg, tinycd_loader=_slow_loader, max_results=2)
            client = TestClient(create_app(rt))

            out = {}
            def _worker(sid):
                out[sid] = client.post("/api/predict", json={"scene_id": sid}).json()

            t1 = threading.Thread(target=_worker, args=("irvine_great_park_construction",))
            t2 = threading.Thread(target=_worker, args=("atlanta_forest_cove_med_loss",))
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            self.assertEqual(len(loads), 1)
            self.assertEqual(out["irvine_great_park_construction"]["scene_id"], "irvine_great_park_construction")
            self.assertEqual(out["atlanta_forest_cove_med_loss"]["scene_id"], "atlanta_forest_cove_med_loss")
            self.assertNotEqual(
                out["irvine_great_park_construction"]["result_id"],
                out["atlanta_forest_cove_med_loss"]["result_id"],
            )

    def test_raw_rgba_layers_square_and_rectangular_alignment_and_parity(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime
        from change_detection.visualization import tinycd_demo_images as tdi

        def _composite_rgba(after_rgb: np.ndarray, rgba_arr: np.ndarray, client_opacity: float) -> np.ndarray:
            eff_alpha = (rgba_arr[..., 3:4].astype(np.float32) / 255.0) * float(client_opacity)
            out = after_rgb.astype(np.float32) * (1.0 - eff_alpha) + rgba_arr[..., :3].astype(np.float32) * eff_alpha
            return np.rint(out).clip(0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)
            tiny = _CountingTinyModel()
            rt = StudioRuntime(
                catalog_config=cfg,
                tinycd_loader=lambda: (tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}),
                max_results=4,
            )
            client = TestClient(create_app(rt))

            # 1) Square 64x64 labeled scene (full_frame)
            r_pred = client.post("/api/predict", json={"scene_id": "atlanta_forest_cove_med_loss"})
            self.assertEqual(r_pred.status_code, 200)
            rid = r_pred.json()["result_id"]
            record = rt.store.get(rid)
            after_sq = record.after

            # Invalid format rejected cleanly
            r_bad_fmt = client.get(f"/api/results/{rid}/layers/prediction?format=webp")
            self.assertEqual(r_bad_fmt.status_code, 400)
            self.assertEqual(r_bad_fmt.json()["error"]["code"], "invalid_layer_format")

            for layer, eff_alpha in (("prediction", 0.55), ("reference", 0.55), ("error", 0.55), ("probability", 0.75)):
                r_rgba = client.get(f"/api/results/{rid}/layers/{layer}?format=rgba")
                self.assertEqual(r_rgba.status_code, 200, layer)
                with Image.open(BytesIO(r_rgba.content)) as im_rgba:
                    self.assertEqual(im_rgba.mode, "RGBA", layer)
                    self.assertEqual(im_rgba.size, (64, 64), layer)
                    rgba_arr = np.asarray(im_rgba, dtype=np.uint8)

                r_blend = client.get(f"/api/results/{rid}/layers/{layer}?alpha={eff_alpha}")
                self.assertEqual(r_blend.status_code, 200, layer)
                with Image.open(BytesIO(r_blend.content)) as im_blend:
                    self.assertEqual(im_blend.mode, "RGB", layer)
                    blend_arr = np.asarray(im_blend, dtype=np.uint8)
                if layer == "probability":
                    # Legacy blended probability retains 104 px footer; raw RGBA stays exact W x H.
                    self.assertEqual(blend_arr.shape[:2], (64 + 104, 64))
                    blend_crop = blend_arr[:64, :, :]
                else:
                    self.assertEqual(blend_arr.shape[:2], (64, 64))
                    blend_crop = blend_arr

                comp = _composite_rgba(after_sq, rgba_arr, eff_alpha)
                max_diff = int(np.max(np.abs(comp.astype(np.int16) - blend_crop.astype(np.int16))))
                self.assertLessEqual(max_diff, 1, f"{layer} blended vs RGBA parity exceeded 1 level ({max_diff})")

            # Cache isolation: blended and rgba entries coexist without collision and never re-run model
            self.assertIn(("rgba", "prediction"), record.layer_cache)
            self.assertIn(("blended", "prediction"), record.layer_cache)
            self.assertEqual(tiny.calls, 1)

            # A fractional opacity must not reuse the cached 55% PNG.
            for alpha in (0.554, 0.55):
                response = client.get(f"/api/results/{rid}/layers/prediction?alpha={alpha}")
                expected = tdi.prediction_overlay(after_sq, record.raw_result["prediction"], alpha)
                with Image.open(BytesIO(response.content)) as image:
                    np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
            self.assertEqual(tiny.calls, 1)

            # 2) Rectangular 112x80 (W=112, H=80) corner alignment and exact scientific RGB colors
            h, w = 80, 112
            rect_a = np.full((h, w, 3), 30, dtype=np.uint8)
            rect_b = np.full((h, w, 3), 30, dtype=np.uint8)
            # Four distinct corner markers (0,0), (0,w-1), (h-1,0), (h-1,w-1)
            rect_a[0:4, 0:4, 0] = 240  # TP corner
            rect_a[h - 4 : h, w - 4 : w, 0] = 240  # FP corner
            rect_lbl = np.zeros((h, w), dtype=np.uint8)
            rect_lbl[0:4, 0:4] = 1  # lost -> TP
            rect_lbl[0:4, w - 4 : w] = 2  # new -> FN
            rect_lbl[h - 4 : h, 0:4] = 255  # excluded -> 255

            # Test direct RGBA helpers for exact corner colors & partial-coverage show_fp=False
            pred_rect = (np.abs(rect_a[:, :, 0].astype(np.int16) - rect_b[:, :, 0].astype(np.int16)) > 128)
            pred_rgba = np.asarray(tdi.prediction_rgba_overlay(pred_rect), dtype=np.uint8)
            self.assertEqual(pred_rgba.shape, (h, w, 4))
            self.assertEqual(tuple(pred_rgba[0, 0]), (*tdi.PREDICTION_COLOR, 255))
            self.assertEqual(tuple(pred_rgba[h - 1, w - 1]), (*tdi.PREDICTION_COLOR, 255))
            self.assertEqual(int(pred_rgba[0, w - 1, 3]), 0)
            self.assertEqual(int(pred_rgba[h - 1, 0, 3]), 0)

            ref_rgba = np.asarray(tdi.reference_mask_rgba_overlay(rect_lbl), dtype=np.uint8)
            self.assertEqual(ref_rgba.shape, (h, w, 4))
            self.assertEqual(tuple(ref_rgba[0, 0]), (*tdi.REFERENCE_CLASS_COLORS[0][1], 255))
            self.assertEqual(tuple(ref_rgba[0, w - 1]), (*tdi.REFERENCE_CLASS_COLORS[1][1], 255))
            self.assertEqual(tuple(ref_rgba[h - 1, 0]), (*tdi.EXCLUDED_COLOR, 255))
            self.assertEqual(int(ref_rgba[h - 1, w - 1, 3]), 0)

            err_full = np.asarray(
                tdi.error_rgba_overlay(pred_rect, (rect_lbl == 1) | (rect_lbl == 2), valid_mask=rect_lbl != 255, show_fp=True),
                dtype=np.uint8,
            )
            self.assertEqual(err_full.shape, (h, w, 4))
            self.assertEqual(tuple(err_full[0, 0]), (*tdi.COMPARISON_COLORS[0][1], 255))  # TP green
            self.assertEqual(tuple(err_full[0, w - 1]), (*tdi.COMPARISON_COLORS[1][1], 255))  # FN purple
            self.assertEqual(tuple(err_full[h - 1, w - 1]), (*tdi.COMPARISON_COLORS[2][1], 255))  # FP orange
            self.assertEqual(tuple(err_full[h - 1, 0]), (*tdi.EXCLUDED_COLOR, 255))  # 255 amber

            err_partial = np.asarray(
                tdi.error_rgba_overlay(pred_rect, (rect_lbl == 1) | (rect_lbl == 2), valid_mask=rect_lbl != 255, show_fp=False),
                dtype=np.uint8,
            )
            self.assertEqual(int(err_partial[h - 1, w - 1, 3]), 0)  # FP hidden when show_fp=False

            # Rectangular upload via API returns exact W x H raw RGBA layers
            r_up = client.post(
                "/api/predict/upload",
                files={"t1": ("a.png", _encode_image(rect_a)), "t2": ("b.png", _encode_image(rect_b))},
            )
            self.assertEqual(r_up.status_code, 200)
            up_rid = r_up.json()["result_id"]
            for layer in ("prediction", "probability"):
                r_lay = client.get(f"/api/results/{up_rid}/layers/{layer}?format=rgba")
                self.assertEqual(r_lay.status_code, 200)
                with Image.open(BytesIO(r_lay.content)) as im:
                    self.assertEqual(im.mode, "RGBA")
                    self.assertEqual(im.size, (w, h))

    def test_levir_train_test_splits_isolation_and_bounded_thumbnails(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)
            levir_root = cfg.resolved_levir_root

            # Populate synthetic train_1 and test_12 (distinct colors so ID resolution is verifiable)
            for split, stem, red_val in (("train", "train_1", 190), ("test", "test_12", 245)):
                for sub in ("A", "B", "label"):
                    (levir_root / split / sub).mkdir(parents=True, exist_ok=True)
                a = np.full((128, 96, 3), 25, dtype=np.uint8)
                a[8:32, 8:32, 0] = red_val
                b = np.full((128, 96, 3), 35, dtype=np.uint8)
                lbl = np.zeros((128, 96), dtype=np.uint8)
                lbl[8:32, 8:32] = 255
                Image.fromarray(a, mode="RGB").save(levir_root / split / "A" / f"{stem}.png")
                Image.fromarray(b, mode="RGB").save(levir_root / split / "B" / f"{stem}.png")
                Image.fromarray(lbl, mode="L").save(levir_root / split / "label" / f"{stem}.png")

            tiny = _CountingTinyModel()
            rt = StudioRuntime(
                catalog_config=cfg,
                tinycd_loader=lambda: (tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}),
                health_probe=lambda: {"status": "ok", "ready": True, "model": {"role": "default_temporal_swap"}},
                max_results=4,
            )
            client = TestClient(create_app(rt))

            # 1) Default catalog, health, benchmark, train, val NEVER scan or read test/ directory!
            orig_is_dir = Path.is_dir
            orig_is_file = Path.is_file
            test_dir_prefix = str((levir_root / "test").resolve())
            touched_test: list[str] = []

            def _guard_is_dir(self_path: Path):
                if str(self_path).startswith(test_dir_prefix):
                    touched_test.append(str(self_path))
                return orig_is_dir(self_path)

            def _guard_is_file(self_path: Path):
                if str(self_path).startswith(test_dir_prefix):
                    touched_test.append(str(self_path))
                return orig_is_file(self_path)

            with mock.patch.object(Path, "is_dir", _guard_is_dir), mock.patch.object(Path, "is_file", _guard_is_file):
                self.assertEqual(client.get("/api/health").status_code, 200)
                self.assertEqual(client.get("/api/scenes").status_code, 200)
                self.assertEqual(client.get("/api/scenes?group=external_all").status_code, 200)
                self.assertEqual(client.get("/api/scenes?group=levir_train").status_code, 200)
                self.assertEqual(client.get("/api/scenes?group=levir_val").status_code, 200)
                self.assertEqual(client.get("/api/benchmark").status_code, 200)
            self.assertEqual(touched_test, [], f"Non-test endpoints must not touch test dir: {touched_test}")

            # 2) Explicit levir_train and levir_test listing + purpose strings + out-of-range rejection
            r_tr = client.get("/api/scenes?group=levir_train").json()
            self.assertEqual([s["id"] for s in r_tr["scenes"]], ["train_1"])
            self.assertIn("eğitildi", r_tr["scenes"][0]["split_purpose_tr"])
            self.assertIsNone(r_tr["scenes"][0]["t1_date"])

            r_te = client.get("/api/scenes?group=levir_test").json()
            self.assertEqual([s["id"] for s in r_te["scenes"]], ["test_12"])
            self.assertIn("Test sahnesi", r_te["scenes"][0]["split_purpose_tr"])
            self.assertFalse(r_te["scenes"][0]["reference"]["is_official_benchmark"])

            # Invalid IDs / out-of-range numbers rejected
            for bad_id in ("test_0", "test_129", "train_446", "val_65", "../test_12"):
                self.assertEqual(client.get(f"/api/scenes/{bad_id}/images/t1").status_code, 404, bad_id)

            # 3) Explicit single test scene image, prediction, and reference resolve identically to test_12
            r_img = client.get("/api/scenes/test_12/images/t1")
            self.assertEqual(r_img.status_code, 200)
            with Image.open(BytesIO(r_img.content)) as im:
                self.assertEqual(im.size, (96, 128))
                self.assertEqual(im.getpixel((10, 10))[0], 245)

            r_pred = client.post("/api/predict", json={"scene_id": "test_12"})
            self.assertEqual(r_pred.status_code, 200)
            pred_body = r_pred.json()
            self.assertEqual(pred_body["scene_id"], "test_12")
            self.assertEqual(pred_body["image"]["width"], 96)
            self.assertEqual(pred_body["image"]["height"], 128)
            self.assertTrue(pred_body["reference"]["available"])
            self.assertEqual(pred_body["reference"]["counts"]["tp"], 24 * 24)
            self.assertEqual(pred_body["reference"]["counts"]["fp"], 0)
            self.assertEqual(pred_body["reference"]["counts"]["fn"], 0)

            # 4) Bounded thumbnail parameter preserves aspect ratio and validates bounds
            r_thumb = client.get("/api/scenes/test_12/images/t1?max_size=64")
            self.assertEqual(r_thumb.status_code, 200)
            with Image.open(BytesIO(r_thumb.content)) as im_t:
                self.assertEqual(im_t.mode, "RGB")
                self.assertEqual(im_t.size, (48, 64))
            self.assertEqual(client.get("/api/scenes/test_12/images/t1?max_size=16").status_code, 400)
            self.assertEqual(client.get("/api/scenes/test_12/images/t1?max_size=512").status_code, 400)

    def test_direction_contract_reverse_inputs_and_four_report_png_downloads(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime

        class _DirectionalTinyModel(torch.nn.Module):
            """Asymmetric synthetic model: responds only where first[:,0] > second[:,0]."""

            def __init__(self):
                super().__init__()
                self.calls = 0
                self.seen_first_means: list[float] = []
                self.seen_second_means: list[float] = []

            def forward(self, first, second):
                self.calls += 1
                self.seen_first_means.append(float(first[:, 0].mean()))
                self.seen_second_means.append(float(second[:, 0].mean()))
                return (first[:, 0:1] > second[:, 0:1] + 0.3).to(torch.float32) * 0.9

        class _DirectionalSiameseModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.seen_orders: list[tuple[float, float]] = []
                self.architecture = "siamese_unet"

            def forward(self, inputs):
                self.calls += 1
                first = inputs[:, 0:1]
                second = inputs[:, 3:4]
                self.seen_orders.append((float(first.mean()), float(second.mean())))
                return torch.where((first - second).abs() > 0.2, torch.tensor(2.0), torch.tensor(-2.0))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)
            tiny = _DirectionalTinyModel()
            siam = _DirectionalSiameseModel()
            rt = StudioRuntime(
                catalog_config=cfg,
                tinycd_loader=lambda: (tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}),
                siamese_loader=lambda _p: siam,
                max_results=4,
            )
            client = TestClient(create_app(rt))

            # Invalid direction rejected with clean API error format
            r_bad_dir = client.post(
                "/api/predict",
                json={"scene_id": "atlanta_forest_cove_med_loss", "direction": "sideways"},
            )
            self.assertEqual(r_bad_dir.status_code, 400)
            self.assertEqual(r_bad_dir.json()["error"]["code"], "invalid_direction")
            self.assertEqual(tiny.calls, 0)

            # 1) Default (omitted direction) -> forward T1 -> T2
            r_fwd = client.post("/api/predict", json={"scene_id": "atlanta_forest_cove_med_loss"})
            self.assertEqual(r_fwd.status_code, 200)
            fwd = r_fwd.json()
            self.assertEqual(fwd["direction"], "forward")
            self.assertEqual(fwd["input_order"], "T1 -> T2")
            self.assertEqual(fwd["model"]["default_direction"], "T1 -> T2")
            self.assertIn("reference", fwd["available_views"])
            self.assertIsNotNone(fwd["reference"]["metrics"]["lost_recall"])
            self.assertGreater(fwd["summary"]["changed_pixels"], 0)
            self.assertEqual(tiny.calls, 1)

            # 2) Reverse direction -> genuinely feeds (T2, T1) into model, hides directional classes
            r_rev = client.post(
                "/api/predict",
                json={"scene_id": "atlanta_forest_cove_med_loss", "direction": "reverse"},
            )
            self.assertEqual(r_rev.status_code, 200)
            rev = r_rev.json()
            self.assertNotEqual(rev["result_id"], fwd["result_id"])
            self.assertEqual(rev["direction"], "reverse")
            self.assertEqual(rev["input_order"], "T2 -> T1")
            self.assertIn("İlk girdi (2023-07-01)", rev["before_title"])
            self.assertIn("İkinci girdi (2020-07-01)", rev["after_title"])
            self.assertNotIn("Önce", rev["before_title"])
            # Asymmetric model proves inputs were genuinely swapped:
            self.assertAlmostEqual(tiny.seen_first_means[0], tiny.seen_second_means[1], places=4)
            self.assertAlmostEqual(tiny.seen_second_means[0], tiny.seen_first_means[1], places=4)
            self.assertEqual(rev["summary"]["changed_pixels"], 0)
            # Reverse hides chronological lost/new classes & directional reference layer, keeps binary ref & 255
            self.assertNotIn("reference", rev["available_views"])
            self.assertNotIn("reference", rev["layers"])
            self.assertTrue(rev["reference"]["available"])
            self.assertEqual(rev["reference"]["counts"]["excluded_pixels"], 64)
            self.assertIsNone(rev["reference"]["counts"]["lost_pixels"])
            self.assertIsNone(rev["reference"]["counts"]["new_pixels"])
            self.assertIsNone(rev["reference"]["metrics"]["lost_recall"])
            self.assertIsNone(rev["reference"]["metrics"]["new_recall"])
            self.assertIsNone(rev["reference"]["class_pixels"])
            self.assertEqual(
                client.get(f"/api/results/{rev['result_id']}/layers/reference?format=rgba").status_code,
                404,
            )
            self.assertEqual(tiny.calls, 2)

            # 3) All 4 report PNG downloads for forward & reverse never re-run TinyCD
            for payload, dir_slug in ((fwd, "t1-t2"), (rev, "t2-t1")):
                rid = payload["result_id"]
                self.assertEqual(
                    set(payload["downloads"].keys()),
                    {"comparison", "prediction", "error", "probability"},
                )
                for key, expected_suffix in (
                    ("comparison", f"_{dir_slug}_karsilastirma.png"),
                    ("prediction", f"_{dir_slug}_tahmin.png"),
                    ("error", f"_{dir_slug}_hata_analizi.png"),
                    ("probability", f"_{dir_slug}_olasilik.png"),
                ):
                    resp = client.get(payload["downloads"][key])
                    self.assertEqual(resp.status_code, 200, (dir_slug, key))
                    self.assertEqual(resp.headers["content-type"], "image/png")
                    self.assertIn(expected_suffix, resp.headers["content-disposition"])
                    with Image.open(BytesIO(resp.content)) as im:
                        self.assertEqual(im.mode, "RGB")
                        if key == "comparison":
                            self.assertGreater(im.size[0], 64 * 3)
                        else:
                            self.assertEqual(im.size[0], 64)
                            self.assertGreater(im.size[1], 64)
            self.assertEqual(tiny.calls, 2)

            # Compare in reverse uses swapped (T2, T1) inputs, strips directional fields, and caches
            r_cmp = client.post(f"/api/results/{rev['result_id']}/compare")
            self.assertEqual(r_cmp.status_code, 200)
            cmp_body = r_cmp.json()
            self.assertEqual(cmp_body["direction"], "reverse")
            self.assertEqual(cmp_body["input_order"], "T2 -> T1")
            self.assertEqual(siam.calls, 1)
            for m in cmp_body["methods"]:
                if m["metrics"] is not None:
                    self.assertIsNone(m["metrics"]["lost_recall"])
                    self.assertIsNone(m["metrics"]["new_recall"])
            # Second compare hit is cached (0 additional Siamese or TinyCD calls)
            self.assertEqual(client.post(f"/api/results/{rev['result_id']}/compare").status_code, 200)
            self.assertEqual(tiny.calls, 2)
            self.assertEqual(siam.calls, 1)

            # 4) Label-free scene omits error download and rejects error report with 404 JSON
            r_noref = client.post("/api/predict", json={"scene_id": "irvine_great_park_construction"})
            noref = r_noref.json()
            self.assertNotIn("error", noref["downloads"])
            r_err_404 = client.get(f"/api/results/{noref['result_id']}/layers/error?format=report")
            self.assertEqual(r_err_404.status_code, 404)
            self.assertIn("application/json", r_err_404.headers["content-type"])

            # 5) Rectangular (112x80) report PNGs preserve W and append non-overlapping footer below H
            rect_a = np.full((80, 112, 3), 25, dtype=np.uint8)
            rect_a[10:30, 10:30, 0] = 240
            rect_b = np.full((80, 112, 3), 30, dtype=np.uint8)
            r_up = client.post(
                "/api/predict/upload",
                files={"t1": ("a.png", _encode_image(rect_a)), "t2": ("b.png", _encode_image(rect_b))},
            )
            self.assertEqual(r_up.status_code, 200)
            up = r_up.json()
            for key in ("prediction", "probability"):
                r_rep = client.get(up["downloads"][key])
                self.assertEqual(r_rep.status_code, 200, key)
                with Image.open(BytesIO(r_rep.content)) as im:
                    self.assertEqual(im.mode, "RGB")
                    self.assertEqual(im.size[0], 112)
                    self.assertGreater(im.size[1], 80)
                    if key == "prediction":
                        # Sample predicted pixel inside (15, 15) should show blue tint over neutral base
                        px = im.getpixel((15, 15))
                        self.assertGreater(px[2], px[0])

    def test_predict_omits_mask_png_serializes_concurrent_compare_and_closes_uploads(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime

        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._build_temp_catalog(Path(tmp))
            rt = StudioRuntime(
                catalog_config=cfg,
                tinycd_loader=lambda: (_CountingTinyModel(), {"epoch": 40, "sha256": "0" * 64}),
                siamese_loader=lambda _p: _CountingSiameseModel(),
                health_probe=lambda: {"status": "ok", "ready": True},
            )
            client = TestClient(create_app(rt))

            r = client.post("/api/predict", json={"scene_id": "val_56"})
            self.assertEqual(r.status_code, 200)
            rid = r.json()["result_id"]
            record = rt.store.get(rid)
            self.assertNotIn("mask_png", record.raw_result)

            # Concurrent first /compare calls execute compute_method_comparison exactly once.
            real_compare = td.compute_method_comparison
            compare_calls = 0
            compare_lock = threading.Lock()

            def slow_compare(*args, **kwargs):
                nonlocal compare_calls
                time.sleep(0.05)
                with compare_lock:
                    compare_calls += 1
                return real_compare(*args, **kwargs)

            results = []
            with mock.patch("studio.backend.app.td.compute_method_comparison", side_effect=slow_compare):
                def _hit():
                    results.append(client.post(f"/api/results/{rid}/compare"))

                t1 = threading.Thread(target=_hit)
                t2 = threading.Thread(target=_hit)
                t1.start()
                t2.start()
                t1.join()
                t2.join()

            self.assertEqual(compare_calls, 1)
            self.assertEqual([resp.status_code for resp in results], [200, 200])
            self.assertEqual(results[0].json(), results[1].json())

            # Oversized t1 upload still closes both t1 and t2 UploadFiles.
            from starlette.datastructures import UploadFile as StarletteUploadFile

            close_count = 0
            orig_close = StarletteUploadFile.close

            async def counting_close(self_file):
                nonlocal close_count
                close_count += 1
                return await orig_close(self_file)

            with mock.patch("studio.backend.app.MAX_UPLOAD_FILE_BYTES", 32), \
                 mock.patch.object(StarletteUploadFile, "close", counting_close):
                resp_big = client.post(
                    "/api/predict/upload",
                    files={"t1": ("a.png", b"X" * 64), "t2": ("b.png", b"Y" * 16)},
                )
            self.assertEqual(resp_big.status_code, 413)
            self.assertGreaterEqual(close_count, 2)

    def test_compare_survives_missing_or_corrupt_benchmark_archive(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import BENCHMARK_UNAVAILABLE_NOTE_TR, create_app
        from studio.backend.runtime import StudioRuntime

        def _make_client(cfg, results_root):
            tiny = _CountingTinyModel()
            siam = _CountingSiameseModel()
            rt = StudioRuntime(
                catalog_config=cfg,
                results_root=results_root,
                tinycd_loader=lambda: (tiny, {"epoch": 40, "sha256": td.CHECKPOINT_SHA256}),
                siamese_loader=lambda _p: siam,
                siamese_checkpoint_path=Path("/nonexistent/fake_siamese.pt"),
            )
            return TestClient(create_app(rt)), tiny

        def _assert_compare_ok(client, tiny, *, expect_note, expect_no_digits=False):
            pred = client.post(
                "/api/predict",
                json={"scene_id": "atlanta_forest_cove_med_loss", "direction": "reverse"},
            )
            self.assertEqual(pred.status_code, 200)
            rid = pred.json()["result_id"]
            self.assertEqual(tiny.calls, 1)

            cmp1 = client.post(f"/api/results/{rid}/compare")
            self.assertEqual(cmp1.status_code, 200)
            body = cmp1.json()
            self.assertEqual(body["result_id"], rid)
            self.assertEqual(body["direction"], "reverse")
            self.assertEqual(body["input_order"], "T2 -> T1")
            self.assertEqual(
                [m["id"] for m in body["methods"]],
                ["pixel_diff", "siamese_unet", "tinycd"],
            )
            for m in body["methods"]:
                self.assertEqual(m["status"], "ready")
                self.assertIn("prediction", m["layers"])
                self.assertIn("error", m["layers"])
                self.assertIsNotNone(m["metrics"]["F1"])
                layer_r = client.get(f"{m['layers']['prediction']}?format=rgba")
                self.assertEqual(layer_r.status_code, 200)
                self.assertEqual(layer_r.headers["content-type"], "image/png")

            note = body["official_benchmark_note_tr"]
            self.assertIsInstance(note, str)
            self.assertEqual(note, expect_note)
            if expect_no_digits:
                self.assertFalse(any(ch.isdigit() for ch in note), f"Unexpected digits in {note!r}")
                for leaked in ("90,42", "77,64", "10,22"):
                    self.assertNotIn(leaked, note)

            # Second compare request must not re-run TinyCD
            cmp2 = client.post(f"/api/results/{rid}/compare")
            self.assertEqual(cmp2.status_code, 200)
            self.assertEqual(tiny.calls, 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = self._build_temp_catalog(tmp_path)

            # 1) Valid default archive -> /benchmark 200 & /compare includes archived note
            c_ok, tiny_ok = _make_client(cfg, None)
            r_bench_ok = c_ok.get("/api/benchmark")
            self.assertEqual(r_bench_ok.status_code, 200)
            expected_real_note = td.format_official_benchmark_note_tr()
            self.assertIn("%90,42", expected_real_note)
            _assert_compare_ok(c_ok, tiny_ok, expect_note=expected_real_note)

            # 2) Default archive missing (results_root=None, mocked default root empty)
            empty_default = tmp_path / "empty_default_results"
            empty_default.mkdir()
            c_def_miss, tiny_def_miss = _make_client(cfg, None)
            with mock.patch.object(td, "TINYCD_RESULTS_ROOT", empty_default):
                r_b = c_def_miss.get("/api/benchmark")
                self.assertEqual(r_b.status_code, 503)
                self.assertEqual(r_b.json()["error"]["code"], "benchmark_archive_unavailable")
                _assert_compare_ok(
                    c_def_miss,
                    tiny_def_miss,
                    expect_note=BENCHMARK_UNAVAILABLE_NOTE_TR,
                    expect_no_digits=True,
                )

            # 3) Custom results_root missing while real default archive IS valid -> NO silent fallback/leak
            missing_custom = tmp_path / "missing_custom_results"
            c_custom_miss, tiny_custom_miss = _make_client(cfg, missing_custom)
            r_b_custom = c_custom_miss.get("/api/benchmark")
            self.assertEqual(r_b_custom.status_code, 503)
            self.assertEqual(r_b_custom.json()["error"]["code"], "benchmark_archive_unavailable")
            orig_loader = td.load_archived_benchmark
            seen_roots = []

            def _spy_loader(results_root=None):
                seen_roots.append(results_root)
                return orig_loader(results_root)

            with mock.patch.object(td, "load_archived_benchmark", side_effect=_spy_loader):
                _assert_compare_ok(
                    c_custom_miss,
                    tiny_custom_miss,
                    expect_note=BENCHMARK_UNAVAILABLE_NOTE_TR,
                    expect_no_digits=True,
                )
            # Each of the 2 /compare calls attempts ONLY missing_custom once (never retries default None)
            self.assertEqual(seen_roots, [missing_custom, missing_custom])

            # 4) Corrupt JSON in custom results_root
            corrupt_root = tmp_path / "corrupt_json_results"
            (corrupt_root / "temporal_swap").mkdir(parents=True)
            (corrupt_root / "temporal_swap" / "summary.json").write_text("{broken json", encoding="utf-8")
            (corrupt_root / "summary.json").write_text("{}", encoding="utf-8")
            c_corrupt, tiny_corrupt = _make_client(cfg, corrupt_root)
            self.assertEqual(c_corrupt.get("/api/benchmark").status_code, 503)
            _assert_compare_ok(
                c_corrupt,
                tiny_corrupt,
                expect_note=BENCHMARK_UNAVAILABLE_NOTE_TR,
                expect_no_digits=True,
            )

            # 5) Missing required key in summary.json
            missing_key_root = tmp_path / "missing_key_results"
            (missing_key_root / "temporal_swap").mkdir(parents=True)
            (missing_key_root / "temporal_swap" / "summary.json").write_text(
                json.dumps({"checkpoint": {"file": "a.pt", "sha256": "abc", "epoch": 40}}),
                encoding="utf-8",
            )
            (missing_key_root / "summary.json").write_text(
                json.dumps({"checkpoint": {"file": "b.pt", "sha256": "def", "epoch": 40}}),
                encoding="utf-8",
            )
            c_mkey, tiny_mkey = _make_client(cfg, missing_key_root)
            self.assertEqual(c_mkey.get("/api/benchmark").status_code, 503)
            _assert_compare_ok(
                c_mkey,
                tiny_mkey,
                expect_note=BENCHMARK_UNAVAILABLE_NOTE_TR,
                expect_no_digits=True,
            )

            # 6) Wrong field types (JSON array root / null official)
            bad_type_root = tmp_path / "bad_type_results"
            (bad_type_root / "temporal_swap").mkdir(parents=True)
            (bad_type_root / "temporal_swap" / "summary.json").write_text("[]", encoding="utf-8")
            (bad_type_root / "summary.json").write_text(json.dumps({"official": None}), encoding="utf-8")
            c_btype, tiny_btype = _make_client(cfg, bad_type_root)
            self.assertEqual(c_btype.get("/api/benchmark").status_code, 503)
            _assert_compare_ok(
                c_btype,
                tiny_btype,
                expect_note=BENCHMARK_UNAVAILABLE_NOTE_TR,
                expect_no_digits=True,
            )


@unittest.skipUnless(
    _fastapi_available() and _real_models_and_featured_ready(),
    "FastAPI deps, local checkpoints, val scenes, or 5 featured external scenes not found",
)
class StudioAPIRealModelTests(unittest.TestCase):
    def test_real_models_val56_val39_and_five_featured_scenes_and_upload(self):
        from fastapi.testclient import TestClient
        from studio.backend.app import create_app
        from studio.backend.runtime import StudioRuntime
        from studio.backend.scenes import FEATURED_EXTERNAL_SCENE_IDS

        rt = StudioRuntime(max_results=2)
        client = TestClient(create_app(rt))

        # Health ready
        h = client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.json()["ready"])

        # Exact val_56 & val_39 parity with tinycd_demo
        r56 = client.post("/api/predict", json={"scene_id": "val_56"}).json()
        self.assertEqual(
            {k: r56["reference"]["counts"][k] for k in ("tp", "fp", "fn")},
            {"tp": 16194, "fp": 1568, "fn": 1612},
        )
        cmp56 = {
            m["id"]: m
            for m in client.post(f"/api/results/{r56['result_id']}/compare").json()["methods"]
        }
        self.assertEqual(
            {k: cmp56["siamese_unet"]["counts"][k] for k in ("tp", "fp", "fn")},
            {"tp": 13696, "fp": 2059, "fn": 4110},
        )

        r39 = client.post("/api/predict", json={"scene_id": "val_39"}).json()
        self.assertEqual(
            {k: r39["reference"]["counts"][k] for k in ("tp", "fp", "fn")},
            {"tp": 65798, "fp": 13073, "fn": 27829},
        )

        # All 5 featured external scenes in exact order (4 verified manual refs + 1 label-free)
        feat = client.get("/api/scenes").json()
        self.assertEqual([s["id"] for s in feat["scenes"]], list(FEATURED_EXTERNAL_SCENE_IDS))
        self.assertEqual(feat["source_external_count"], 16)

        for idx, sid in enumerate(FEATURED_EXTERNAL_SCENE_IDS):
            res = client.post("/api/predict", json={"scene_id": sid})
            self.assertEqual(res.status_code, 200, sid)
            body = res.json()
            self.assertEqual(body["scene_id"], sid)
            self.assertFalse(body["reference"]["is_official_benchmark"])
            if idx == 0:
                self.assertEqual(body["reference"]["status"], "none")
                self.assertFalse(body["reference"]["available"])
                self.assertIsNone(body["reference"]["metrics"])
            else:
                self.assertEqual(body["reference"]["status"], "verified")
                self.assertTrue(body["reference"]["available"])
                self.assertFalse(body["reference"]["reviewed"])
                self.assertIsNotNone(body["reference"]["metrics"]["F1"])
            dl = client.get(body["comparison_download_url"])
            self.assertEqual(dl.status_code, 200, sid)
            with Image.open(BytesIO(dl.content)) as im:
                self.assertEqual(im.mode, "RGB")

        # Real upload flow with two PNGs taken from a 128x128 crop of Irvine
        scenes_by_id = {s["id"]: s for s in s25b.load_external_demo_scenes()}
        t1_arr = td.load_demo_image(scenes_by_id["irvine_great_park_construction"]["t1_path"])[:128, :128]
        t2_arr = td.load_demo_image(scenes_by_id["irvine_great_park_construction"]["t2_path"])[:128, :128]
        up_res = client.post(
            "/api/predict/upload",
            files={"t1": ("t1.png", _encode_image(t1_arr, "PNG")), "t2": ("t2.jpg", _encode_image(t2_arr, "JPEG"))},
            data={"title": "Yerel Yükleme Denemesi"},
        )
        self.assertEqual(up_res.status_code, 200)
        up_body = up_res.json()
        self.assertEqual(up_body["image"]["width"], 128)
        self.assertEqual(up_body["image"]["height"], 128)
        self.assertEqual(up_body["reference"]["status"], "none")
        self.assertEqual(client.get(up_body["comparison_download_url"]).status_code, 200)


if __name__ == "__main__":
    unittest.main()
