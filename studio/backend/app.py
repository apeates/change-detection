"""Local FastAPI application for Building Change Detection Studio.

Binds strictly to 127.0.0.1 (single worker), reuses existing verified TinyCD / Siamese /
pixel-diff Python code directly, keeps bounded in-memory results, never exposes local
filesystem paths or tracebacks, and never accesses the official LEVIR-CD test directory.
"""

from __future__ import annotations

import asyncio
from io import BytesIO
import math
from pathlib import Path
import re

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

import tinycd_demo as td
import tinycd_demo_images as tdi
from studio.backend.runtime import (
    ResultExpiredError,
    ResultNotFoundError,
    StoredResult,
    StudioRuntime,
)
from studio.backend.scenes import list_scenes, resolve_scene_internal
from studio.backend.uploads import (
    MAX_UPLOAD_FILE_BYTES,
    UploadValidationError,
    validate_uploaded_pair,
)


DEV_CORS_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
)
SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
DEFAULT_ALPHA = 0.55
MIN_ALPHA = 0.20
MAX_ALPHA = 0.90
REPORT_PROBABILITY_ALPHA = 0.75
MIN_THUMB_SIZE = 48
MAX_THUMB_SIZE = 256
ALLOWED_DIRECTIONS = ("forward", "reverse")
ALLOWED_LAYER_FORMATS = ("blended", "rgba", "report")
REPORT_LAYER_SLUGS = {
    "prediction": "tahmin",
    "error": "hata_analizi",
    "probability": "olasilik",
}


class PredictSceneRequest(BaseModel):
    scene_id: str = Field(..., min_length=1, max_length=120)
    direction: str = Field(default="forward", max_length=24)


def _error_response(status_code: int, code: str, message_tr: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message_tr": message_tr}},
    )


def _safe_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _sanitize_metrics(metrics: dict | None) -> dict | None:
    if metrics is None:
        return None
    return {k: _safe_float(v) for k, v in metrics.items()}


def _sanitize_counts(counts: dict | None) -> dict | None:
    if counts is None:
        return None
    out = {}
    for k, v in counts.items():
        if isinstance(v, bool) or v is None:
            out[k] = v
        elif isinstance(v, (int,)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def _direction_slug(direction: str) -> str:
    return "t2-t1" if direction == "reverse" else "t1-t2"


def _input_order_label(direction: str) -> str:
    return "T2 -> T1" if direction == "reverse" else "T1 -> T2"


def _download_filename(record: StoredResult, kind_slug: str) -> str:
    stem = SAFE_FILENAME_RE.sub("_", str(record.scene_id or "yuklenen_cift")).strip("_") or "sahne"
    return f"{stem}_{_direction_slug(record.direction)}_{kind_slug}.png"


def _strip_directional_fields(counts: dict | None, metrics: dict | None) -> tuple[dict | None, dict | None]:
    """Hide chronological lost/new class recall & counts when input order is reversed."""
    clean_counts = dict(counts) if counts is not None else None
    if clean_counts is not None:
        for key in ("lost_hits", "lost_pixels", "new_hits", "new_pixels"):
            if key in clean_counts:
                clean_counts[key] = None
    clean_metrics = dict(metrics) if metrics is not None else None
    if clean_metrics is not None:
        for key in ("lost_recall", "new_recall"):
            if key in clean_metrics:
                clean_metrics[key] = None
    return clean_counts, clean_metrics


def _reference_payload(raw: dict, *, direction: str = "forward") -> dict:
    ref_mask = raw.get("reference")
    label_mask = raw.get("label_mask")
    full_coverage = bool(raw.get("full_coverage", True))
    status = str(raw.get("reference_status", "none"))
    is_manual = bool(raw.get("is_manual_external_ref", False))
    is_reverse = direction == "reverse"

    class_pixels = None
    if label_mask is not None and not is_reverse:
        class_pixels = {
            "0": int((label_mask == 0).sum()),
            "1": int((label_mask == 1).sum()),
            "2": int((label_mask == 2).sum()),
            "255": int((label_mask == 255).sum()),
        }

    scoring_state = None
    counts = None
    metrics = None
    if ref_mask is not None:
        raw_counts, raw_metrics = td.score_prediction(
            raw["prediction"], ref_mask, label_mask=label_mask, full_coverage=full_coverage
        )
        counts = _sanitize_counts(raw_counts)
        metrics = _sanitize_metrics(raw_metrics)
        if is_reverse:
            counts, metrics = _strip_directional_fields(counts, metrics)
        scoring_state = td.classify_reference_scoring_state(raw_counts)

    if is_reverse:
        direction_note_tr = (
            "Ters sıra (T2 -> T1) · İkili değişim değerlendirmesi; kronolojik yapım/yıkım sınıfları gösterilmez."
        )
    elif is_manual:
        direction_note_tr = (
            "TinyCD yalnızca ikili değişim tespiti yapar; yapım/yıkım ayrımı manuel referans etiketinden gelir."
        )
    else:
        direction_note_tr = "TinyCD yalnızca ikili değişim tespiti yapar."

    return {
        "status": status,
        "available": ref_mask is not None,
        "coverage": str(raw.get("reference_coverage", "none")),
        "full_coverage": bool(full_coverage) if ref_mask is not None else False,
        "reviewed": bool(raw.get("reference_reviewed", False)),
        "is_manual_external": is_manual,
        "is_official_benchmark": False,
        "direction_note_tr": direction_note_tr,
        "scope_note_tr": str(raw.get("reference_scope_note_tr") or ""),
        "warning_tr": raw.get("reference_warning_tr"),
        "error_tr": raw.get("reference_error"),
        "scoring_state": scoring_state,
        "counts": counts,
        "metrics": metrics,
        "class_pixels": class_pixels,
    }


def _result_payload(record: StoredResult) -> dict:
    raw = record.raw_result
    rid = record.result_id
    height, width = raw["prediction"].shape
    is_reverse = record.direction == "reverse"
    ref_info = _reference_payload(raw, direction=record.direction)
    has_ref = ref_info["available"]
    has_manual_label = (raw.get("label_mask") is not None) and (not is_reverse)

    layers = {
        "prediction": f"/api/results/{rid}/layers/prediction",
        "probability": f"/api/results/{rid}/layers/probability",
    }
    available_views = ["prediction", "probability"]
    if has_ref:
        layers["error"] = f"/api/results/{rid}/layers/error"
        available_views.insert(0, "error")
    if has_manual_label:
        layers["reference"] = f"/api/results/{rid}/layers/reference"
        available_views.append("reference")
    available_views.append("compare")

    downloads: dict[str, str] = {
        "comparison": f"/api/results/{rid}/comparison.png",
        "prediction": f"/api/results/{rid}/layers/prediction?format=report",
        "probability": f"/api/results/{rid}/layers/probability?format=report",
    }
    if has_ref:
        downloads["error"] = f"/api/results/{rid}/layers/error?format=report"

    return {
        "result_id": rid,
        "source_kind": record.source_kind,
        "scene_id": record.scene_id,
        "direction": record.direction,
        "input_order": _input_order_label(record.direction),
        "title": raw.get("display_title") or raw.get("scene"),
        "before_title": raw.get("before_title", "Önce (T1)"),
        "after_title": raw.get("after_title", "Sonra (T2)"),
        "scene": record.scene_public,
        "image": {
            "width": int(width),
            "height": int(height),
            "tile_size": int(td.TILE_SIZE),
            "tiles": int(td.tile_count_for_shape(height, width)),
        },
        "model": {
            "name": "TinyCD",
            "role": "default_temporal_swap",
            "checkpoint_file": td.CHECKPOINT_NAME,
            "epoch": int(td.EPOCH),
            "threshold": float(td.THRESHOLD),
            "decision": "p > 0.5",
            "default_direction": "T1 -> T2",
            "direction": _input_order_label(record.direction),
        },
        "elapsed_seconds": round(float(raw["elapsed"]), 4),
        "summary": td.summarize_prediction_mask(raw["prediction"]),
        "reference": ref_info,
        "available_views": available_views,
        "layers": layers,
        "downloads": downloads,
        "compare_url": f"/api/results/{rid}/compare",
        "comparison_download_url": f"/api/results/{rid}/comparison.png",
    }


async def _read_upload_bounded(upload: UploadFile, *, field_name: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    limit = MAX_UPLOAD_FILE_BYTES
    try:
        while True:
            chunk = await upload.read(256 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise UploadValidationError(
                    "upload_too_large",
                    f"{field_name} dosyası tek dosya boyut sınırını ({limit // (1024 * 1024)} MB) aşıyor.",
                    status_code=413,
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        await upload.close()


def _validate_alpha(alpha: float) -> float:
    if not math.isfinite(alpha) or alpha < MIN_ALPHA or alpha > MAX_ALPHA:
        raise ValueError(f"alpha değeri [{MIN_ALPHA}, {MAX_ALPHA}] aralığında olmalıdır.")
    return float(alpha)


def _render_layer_png(
    record: StoredResult,
    layer: str,
    alpha: float | None,
    *,
    fmt: str = "blended",
) -> bytes:
    if fmt not in ALLOWED_LAYER_FORMATS:
        raise ValueError(f"Desteklenmeyen katman biçimi: {fmt!r}")
    if fmt == "rgba":
        cache_key = ("rgba", layer, 100)
    elif fmt == "report":
        cache_key = ("report", layer, 100)
    else:
        alpha_val = DEFAULT_ALPHA if alpha is None else float(alpha)
        cache_key = ("blended", layer, int(round(alpha_val * 100)))
    cached = record.layer_cache.get(cache_key)
    if cached is not None:
        return cached

    raw = record.raw_result
    after = record.after
    ref = raw.get("reference")
    valid_mask = raw.get("valid_mask")
    full_cov = bool(raw.get("full_coverage", True))
    is_reverse = record.direction == "reverse"
    title = raw.get("display_title") or raw.get("scene") or "Bina Değişimi"

    if fmt == "report":
        if layer == "prediction":
            img = tdi.prediction_report_image(
                after, raw["prediction"], title=title, alpha=DEFAULT_ALPHA
            )
        elif layer == "error":
            if ref is None:
                raise LookupError("error_layer_unavailable")
            img = tdi.comparison_image(
                after,
                raw["prediction"],
                ref,
                scene=raw.get("scene") or "sahne",
                alpha=DEFAULT_ALPHA,
                valid_mask=valid_mask,
                show_fp=full_cov,
                title=title,
            )
        elif layer == "probability":
            img = tdi.probability_heatmap(
                after,
                raw["probabilities"],
                threshold=td.THRESHOLD,
                alpha=REPORT_PROBABILITY_ALPHA,
                title=title,
            )
        else:
            raise ValueError(f"Desteklenmeyen rapor katmanı: {layer!r}")
    elif fmt == "rgba":
        if layer == "prediction":
            img = tdi.prediction_rgba_overlay(raw["prediction"])
        elif layer == "probability":
            img = tdi.probability_rgba_overlay(raw["probabilities"])
        elif layer == "reference":
            if is_reverse or raw.get("label_mask") is None:
                raise LookupError("reference_layer_unavailable")
            img = tdi.reference_mask_rgba_overlay(raw["label_mask"])
        elif layer == "error":
            if ref is None:
                raise LookupError("error_layer_unavailable")
            img = tdi.error_rgba_overlay(
                raw["prediction"], ref, valid_mask=valid_mask, show_fp=full_cov
            )
        elif layer == "pixel_diff_prediction":
            img = tdi.prediction_rgba_overlay(raw["baseline_prediction"])
        elif layer == "pixel_diff_error":
            if ref is None:
                raise LookupError("error_layer_unavailable")
            img = tdi.error_rgba_overlay(
                raw["baseline_prediction"], ref, valid_mask=valid_mask, show_fp=full_cov
            )
        elif layer == "siamese_prediction":
            siam_pred = raw.get("siamese_prediction")
            if siam_pred is None:
                raise LookupError("siamese_layer_unavailable")
            img = tdi.prediction_rgba_overlay(siam_pred)
        elif layer == "siamese_error":
            siam_pred = raw.get("siamese_prediction")
            if siam_pred is None or ref is None:
                raise LookupError("siamese_layer_unavailable")
            img = tdi.error_rgba_overlay(
                siam_pred, ref, valid_mask=valid_mask, show_fp=full_cov
            )
        else:
            raise ValueError(f"Desteklenmeyen katman türü: {layer!r}")
    else:
        alpha_val = DEFAULT_ALPHA if alpha is None else float(alpha)
        if layer == "prediction":
            img = tdi.prediction_overlay(after, raw["prediction"], alpha=alpha_val)
        elif layer == "probability":
            img = tdi.probability_heatmap(
                after, raw["probabilities"], threshold=td.THRESHOLD, alpha=min(0.95, max(alpha_val, 0.45))
            )
        elif layer == "reference":
            if is_reverse or raw.get("label_mask") is None:
                raise LookupError("reference_layer_unavailable")
            img = tdi.reference_mask_overlay(after, raw["label_mask"], alpha=alpha_val)
        elif layer == "error":
            if ref is None:
                raise LookupError("error_layer_unavailable")
            img = tdi.error_overlay(
                after, raw["prediction"], ref, alpha=alpha_val, valid_mask=valid_mask, show_fp=full_cov
            )
        elif layer == "pixel_diff_prediction":
            img = tdi.prediction_overlay(after, raw["baseline_prediction"], alpha=alpha_val)
        elif layer == "pixel_diff_error":
            if ref is None:
                raise LookupError("error_layer_unavailable")
            img = tdi.error_overlay(
                after, raw["baseline_prediction"], ref, alpha=alpha_val, valid_mask=valid_mask, show_fp=full_cov
            )
        elif layer == "siamese_prediction":
            siam_pred = raw.get("siamese_prediction")
            if siam_pred is None:
                raise LookupError("siamese_layer_unavailable")
            img = tdi.prediction_overlay(after, siam_pred, alpha=alpha_val)
        elif layer == "siamese_error":
            siam_pred = raw.get("siamese_prediction")
            if siam_pred is None or ref is None:
                raise LookupError("siamese_layer_unavailable")
            img = tdi.error_overlay(
                after, siam_pred, ref, alpha=alpha_val, valid_mask=valid_mask, show_fp=full_cov
            )
        else:
            raise ValueError(f"Desteklenmeyen katman türü: {layer!r}")

    data = tdi.png_bytes(img)
    record.layer_cache[cache_key] = data
    return data


def _render_comparison_png(record: StoredResult) -> bytes:
    if record.comparison_png_cache is not None:
        return record.comparison_png_cache
    raw = record.raw_result
    img = tdi.triptych_comparison_image(
        record.before,
        record.after,
        raw["prediction"],
        title=raw.get("display_title") or raw.get("scene") or "Bina Değişimi",
        before_title=raw.get("before_title", "Önce (T1)"),
        after_title=raw.get("after_title", "Sonra (T2)"),
        reference=raw.get("reference"),
        valid_mask=raw.get("valid_mask"),
        show_fp=bool(raw.get("full_coverage", True)),
        alpha=DEFAULT_ALPHA,
    )
    data = tdi.png_bytes(img)
    record.comparison_png_cache = data
    return data


def create_app(runtime: StudioRuntime | None = None) -> FastAPI:
    rt = runtime or StudioRuntime()
    app = FastAPI(
        title="Building Change Detection Studio API",
        version="0.2.0",
        description="Yerel TinyCD bina değişimi analiz ve yöntem kıyası API'si.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(DEV_CORS_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.state.runtime = rt

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return _error_response(
            500,
            "internal_error",
            "İstek işlenirken beklenmeyen bir sunucu hatası oluştu.",
        )

    @app.get("/api/health")
    async def get_health():
        status = rt.check_health()
        http_code = 200 if status["ready"] else 503
        return JSONResponse(status_code=http_code, content=status)

    @app.get("/api/scenes")
    async def get_scenes(group: str = Query(default="featured")):
        try:
            return list_scenes(group=group, config=rt.catalog_config)
        except ValueError:
            return _error_response(
                400,
                "invalid_scene_group",
                "Geçersiz sahne grubu. Desteklenen değerler: featured, external_all, levir_train, levir_val, levir_test.",
            )

    @app.get("/api/scenes/{scene_id}/images/{date}")
    async def get_scene_image(
        scene_id: str,
        date: str,
        max_size: int | None = Query(default=None),
    ):
        if date not in ("t1", "t2"):
            return _error_response(
                400,
                "invalid_image_date",
                "Görüntü tarihi yalnızca 't1' veya 't2' olabilir.",
            )
        if max_size is not None and (max_size < MIN_THUMB_SIZE or max_size > MAX_THUMB_SIZE):
            return _error_response(
                400,
                "invalid_max_size",
                f"Önizleme boyutu {MIN_THUMB_SIZE} ile {MAX_THUMB_SIZE} piksel arasında olmalıdır.",
            )
        resolved = resolve_scene_internal(scene_id, config=rt.catalog_config)
        if resolved is None:
            return _error_response(404, "scene_not_found", "İstenen sahne bulunamadı.")
        img_path = Path(resolved["t1_path"] if date == "t1" else resolved["t2_path"])
        if not img_path.is_file():
            return _error_response(
                404,
                "scene_image_missing",
                "Sahneye ait yerel görüntü dosyası hazır değil.",
            )

        def _read_png() -> bytes:
            with Image.open(img_path) as im:
                if max_size is None and (im.format or "").upper() == "PNG" and im.mode == "RGB":
                    return img_path.read_bytes()
                rgb = im.convert("RGB")
                if max_size is not None:
                    rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                buf = BytesIO()
                rgb.save(buf, format="PNG")
                return buf.getvalue()

        try:
            payload = await asyncio.to_thread(_read_png)
        except OSError:
            return _error_response(500, "scene_image_unreadable", "Yerel görüntü dosyası okunamadı.")
        return Response(
            content=payload,
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=300"},
        )

    @app.get("/api/benchmark")
    async def get_benchmark():
        try:
            return await asyncio.to_thread(td.load_archived_benchmark, rt.results_root)
        except (OSError, ValueError, KeyError):
            return _error_response(
                503,
                "benchmark_archive_unavailable",
                "Arşivlenmiş resmi LEVIR-CD test sonuçları okunamadı.",
            )

    @app.post("/api/predict")
    async def post_predict(body: PredictSceneRequest):
        if body.direction not in ALLOWED_DIRECTIONS:
            return _error_response(
                400,
                "invalid_direction",
                "Geçersiz görüntü sırası. Desteklenen değerler: forward, reverse.",
            )
        resolved = resolve_scene_internal(body.scene_id, config=rt.catalog_config)
        if resolved is None:
            return _error_response(404, "scene_not_found", "İstenen sahne bulunamadı.")
        t1_path = Path(resolved["t1_path"])
        t2_path = Path(resolved["t2_path"])
        if not (t1_path.is_file() and t2_path.is_file()):
            return _error_response(
                409,
                "scene_images_missing",
                "Sahnenin yerel görüntü çifti hazır değil; önce hazırlama komutu çalıştırılmalıdır.",
            )

        direction = body.direction

        def _predict_preset() -> StoredResult:
            t1_img = td.load_demo_image(t1_path)
            t2_img = td.load_demo_image(t2_path)
            if direction == "reverse":
                first_img, second_img = t2_img, t1_img
                pub = resolved.get("public") or {}
                t1_date = pub.get("t1_date")
                t2_date = pub.get("t2_date")
                before_title = f"İlk girdi ({t2_date})" if t2_date else "İlk girdi (T2)"
                after_title = f"İkinci girdi ({t1_date})" if t1_date else "İkinci girdi (T1)"
                display_title = f"{resolved['display_title']} · Ters sıra"
            else:
                first_img, second_img = t1_img, t2_img
                before_title = resolved["before_title"]
                after_title = resolved["after_title"]
                display_title = resolved["display_title"]

            model, _ = rt.get_tinycd()
            raw = rt.run_serialized(
                td.build_scene_result,
                model,
                resolved["split"],
                resolved["sample"],
                first_img,
                second_img,
                has_reference=resolved["has_reference"],
                reference_path=resolved["reference_path"],
                reference_expected_sha256=resolved["reference_expected_sha256"],
                multiclass_reference=resolved["multiclass_reference"],
                reference_coverage=resolved["reference_coverage"],
                reference_reviewed=resolved["reference_reviewed"],
                reference_status=resolved["reference_status"],
                reference_warning_tr=resolved["reference_warning_tr"],
                reference_scope_note_tr=resolved["reference_scope_note_tr"],
                display_title=display_title,
                before_title=before_title,
                after_title=after_title,
                data_root=rt.catalog_config.resolved_levir_root,
            )
            return rt.store.put(
                source_kind="preset",
                scene_id=resolved["id"],
                scene_public=resolved["public"],
                before=first_img,
                after=second_img,
                raw_result=raw,
                direction=direction,
            )

        try:
            record = await asyncio.to_thread(_predict_preset)
        except FileNotFoundError:
            return _error_response(
                503,
                "model_unavailable",
                "Varsayılan TinyCD modeli veya kaynak dosyaları hazır değil.",
            )
        except (OSError, ValueError, RuntimeError):
            return _error_response(
                503,
                "prediction_failed",
                "Model yüklenemedi veya sahne tahmini çalıştırılamadı.",
            )
        return _result_payload(record)

    @app.post("/api/predict/upload")
    async def post_predict_upload(
        t1: UploadFile = File(...),
        t2: UploadFile = File(...),
        title: str | None = Form(default=None),
    ):
        try:
            t1_bytes = await _read_upload_bounded(t1, field_name="T1 (önce)")
            t2_bytes = await _read_upload_bounded(t2, field_name="T2 (sonra)")
            before, after, clean_title = await asyncio.to_thread(
                validate_uploaded_pair, t1_bytes, t2_bytes, title=title
            )
        except UploadValidationError as exc:
            return _error_response(exc.status_code, exc.code, exc.message_tr)

        def _predict_upload() -> StoredResult:
            model, _ = rt.get_tinycd()
            raw = rt.run_serialized(
                td.build_scene_result,
                model,
                "upload",
                "upload_pair",
                before,
                after,
                has_reference=False,
                multiclass_reference=False,
                reference_coverage="none",
                reference_reviewed=False,
                reference_status="none",
                reference_scope_note_tr="Kullanıcı yüklemesi (etiketsiz akış; coğrafi hizalama kullanıcı sorumluluğundadır).",
                display_title=clean_title,
                before_title="Yüklenen T1 (Önce)",
                after_title="Yüklenen T2 (Sonra)",
            )
            return rt.store.put(
                source_kind="upload",
                scene_id=None,
                scene_public=None,
                before=before,
                after=after,
                raw_result=raw,
            )

        try:
            record = await asyncio.to_thread(_predict_upload)
        except FileNotFoundError:
            return _error_response(
                503,
                "model_unavailable",
                "Varsayılan TinyCD modeli veya kaynak dosyaları hazır değil.",
            )
        except (OSError, ValueError, RuntimeError):
            return _error_response(
                503,
                "prediction_failed",
                "Yüklenen görüntü çiftinde tahmin çalıştırılamadı.",
            )
        return _result_payload(record)

    def _get_record_or_error(result_id: str) -> tuple[StoredResult | None, JSONResponse | None]:
        try:
            return rt.store.get(result_id), None
        except ResultExpiredError:
            return None, _error_response(
                410,
                "result_expired",
                "Sonuç bellek sınırından veya süre dolumundan dolayı temizlendi; tahmini yeniden çalıştırın.",
            )
        except ResultNotFoundError:
            return None, _error_response(404, "result_not_found", "İstenen tahmin sonucu bulunamadı.")

    @app.get("/api/results/{result_id}/layers/{layer}")
    async def get_result_layer(
        result_id: str,
        layer: str,
        alpha: float | None = Query(default=None),
        format: str = Query(default="blended"),
    ):
        record, err = _get_record_or_error(result_id)
        if err is not None:
            return err
        if format not in ALLOWED_LAYER_FORMATS:
            return _error_response(
                400,
                "invalid_layer_format",
                "Geçersiz katman biçimi. Desteklenen değerler: blended, rgba, report.",
            )
        clean_alpha: float | None = None
        if format == "blended":
            try:
                clean_alpha = _validate_alpha(DEFAULT_ALPHA if alpha is None else alpha)
            except ValueError:
                return _error_response(
                    400,
                    "invalid_alpha",
                    f"alpha parametresi {MIN_ALPHA} ile {MAX_ALPHA} arasında olmalıdır.",
                )
        try:
            png = await asyncio.to_thread(_render_layer_png, record, layer, clean_alpha, fmt=format)
        except LookupError as exc:
            return _error_response(
                404,
                str(exc),
                "İstenen analiz katmanı bu sonuç için kullanılabilir değil.",
            )
        except ValueError:
            return _error_response(
                400,
                "invalid_layer",
                "Desteklenmeyen katman adı.",
            )
        headers = {"Cache-Control": "no-store"}
        if format == "report":
            slug = REPORT_LAYER_SLUGS.get(layer, layer)
            headers["Content-Disposition"] = f'attachment; filename="{_download_filename(record, slug)}"'
        return Response(
            content=png,
            media_type="image/png",
            headers=headers,
        )

    @app.post("/api/results/{result_id}/compare")
    async def post_result_compare(result_id: str):
        record, err = _get_record_or_error(result_id)
        if err is not None:
            return err

        def _compare() -> list[dict]:
            if record.comparison_methods is not None:
                return record.comparison_methods
            methods = rt.run_serialized(
                td.compute_method_comparison,
                record.raw_result,
                record.before,
                record.after,
                siamese_loader=rt.get_siamese,
                siamese_checkpoint=rt.siamese_checkpoint_path,
            )
            record.comparison_methods = methods
            return methods

        methods = await asyncio.to_thread(_compare)
        rid = record.result_id
        has_ref = record.raw_result.get("reference") is not None
        out_methods = []
        for m in methods:
            mid = m["id"]
            layers = {}
            if m["status"] == "ready":
                if mid == "tinycd":
                    layers["prediction"] = f"/api/results/{rid}/layers/prediction"
                    if has_ref:
                        layers["error"] = f"/api/results/{rid}/layers/error"
                elif mid == "pixel_diff":
                    layers["prediction"] = f"/api/results/{rid}/layers/pixel_diff_prediction"
                    if has_ref:
                        layers["error"] = f"/api/results/{rid}/layers/pixel_diff_error"
                elif mid == "siamese_unet":
                    layers["prediction"] = f"/api/results/{rid}/layers/siamese_prediction"
                    if has_ref:
                        layers["error"] = f"/api/results/{rid}/layers/siamese_error"
            counts = _sanitize_counts(m["counts"])
            metrics = _sanitize_metrics(m["metrics"])
            if record.direction == "reverse":
                counts, metrics = _strip_directional_fields(counts, metrics)
            out_methods.append(
                {
                    "id": mid,
                    "name": m["name"],
                    "decision_rule": m["decision_rule"],
                    "status": m["status"],
                    "unavailable_reason": m["unavailable_reason"],
                    "summary": m["summary"],
                    "scoring_state": m["scoring_state"],
                    "counts": counts,
                    "metrics": metrics,
                    "layers": layers,
                }
            )
        return {
            "result_id": rid,
            "direction": record.direction,
            "input_order": _input_order_label(record.direction),
            "reference": _reference_payload(record.raw_result, direction=record.direction),
            "methods": out_methods,
            "official_benchmark_note_tr": (
                "LEVIR-CD resmi test F1'i (128 çift): Piksel Farkı %10,22, "
                "Siamese U-Net %77,64, TinyCD (Temporal Swap) %90,42."
            ),
        }

    @app.get("/api/results/{result_id}/comparison.png")
    async def get_result_comparison_png(result_id: str):
        record, err = _get_record_or_error(result_id)
        if err is not None:
            return err
        png = await asyncio.to_thread(_render_comparison_png, record)
        return Response(
            content=png,
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="{_download_filename(record, "karsilastirma")}"',
                "Cache-Control": "no-store",
            },
        )

    return app


app = create_app()
