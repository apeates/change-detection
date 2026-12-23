"""Local FastAPI application for Building Change Detection Studio.

Binds strictly to 127.0.0.1 (single worker), reuses existing verified TinyCD / Siamese /
pixel-diff Python code directly, keeps bounded in-memory results, never exposes local
filesystem paths or tracebacks, and never accesses the official LEVIR-CD test directory.
"""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image

from change_detection.evaluation.metrics import ReferenceSpec
from change_detection.inference import tinycd as td
from studio.backend.payloads import (
    ALLOWED_DIRECTIONS,
    PredictSceneRequest,
    compare_payload,
    error_response as _error_response,
    input_order_label as _input_order_label,
    reference_payload as _reference_payload,
    result_payload as _result_payload,
    safe_float as _safe_float,
    sanitize_counts as _sanitize_counts,
    sanitize_metrics as _sanitize_metrics,
    strip_directional_fields as _strip_directional_fields,
)
from studio.backend.rendering import (
    ALLOWED_LAYER_FORMATS,
    DEFAULT_ALPHA,
    MAX_ALPHA,
    MIN_ALPHA,
    PREDICTION_KEYS,
    REPORT_LAYER_SLUGS,
    REPORT_PROBABILITY_ALPHA,
    SAFE_FILENAME_RE,
    direction_slug as _direction_slug,
    download_filename as _download_filename,
    render_comparison_png as _render_comparison_png,
    render_layer_png as _render_layer_png,
    validate_alpha as _validate_alpha,
)
from studio.backend.runtime import (
    ResultExpiredError,
    ResultNotFoundError,
    StoredResult,
    StudioRuntime,
)
from studio.backend.scenes import list_scenes, resolve_scene_image_path, resolve_scene_internal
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
MIN_THUMB_SIZE = 48
MAX_THUMB_SIZE = 256


async def _read_upload_bounded(upload: UploadFile, *, field_name: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    limit = MAX_UPLOAD_FILE_BYTES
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


def _official_benchmark_note_tr(results_root: Path | None) -> str:
    try:
        return td.format_official_benchmark_note_tr(results_root)
    except (OSError, ValueError, KeyError):
        return td.format_official_benchmark_note_tr()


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
            return list_scenes(
                group=group,
                config=rt.catalog_config,
                manifest_cache=rt.manifest_cache,
            )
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
        img_path = resolve_scene_image_path(
            scene_id,
            date,
            config=rt.catalog_config,
            manifest_cache=rt.manifest_cache,
        )
        if img_path is None:
            return _error_response(404, "scene_not_found", "İstenen sahne bulunamadı.")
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
        resolved = resolve_scene_internal(
            body.scene_id,
            config=rt.catalog_config,
            manifest_cache=rt.manifest_cache,
        )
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

            ref_spec = ReferenceSpec(
                has_reference=resolved["has_reference"],
                path=resolved["reference_path"],
                expected_sha256=resolved["reference_expected_sha256"],
                multiclass=resolved["multiclass_reference"],
                coverage=resolved["reference_coverage"],
                reviewed=resolved["reference_reviewed"],
                status=resolved["reference_status"],
                warning_tr=resolved["reference_warning_tr"],
                scope_note_tr=resolved["reference_scope_note_tr"],
            )
            model, _ = rt.get_tinycd()
            raw = rt.run_serialized(
                td.build_scene_result,
                model,
                resolved["split"],
                resolved["sample"],
                first_img,
                second_img,
                reference_spec=ref_spec,
                display_title=display_title,
                before_title=before_title,
                after_title=after_title,
                data_root=rt.catalog_config.resolved_levir_root,
                include_mask_png=False,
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
        finally:
            await t1.close()
            await t2.close()

        def _predict_upload() -> StoredResult:
            ref_spec = ReferenceSpec(
                has_reference=False,
                multiclass=False,
                coverage="none",
                reviewed=False,
                status="none",
                scope_note_tr="Kullanıcı yüklemesi (etiketsiz akış; coğrafi hizalama kullanıcı sorumluluğundadır).",
            )
            model, _ = rt.get_tinycd()
            raw = rt.run_serialized(
                td.build_scene_result,
                model,
                "upload",
                "upload_pair",
                before,
                after,
                reference_spec=ref_spec,
                display_title=clean_title,
                before_title="Yüklenen T1 (Önce)",
                after_title="Yüklenen T2 (Sonra)",
                include_mask_png=False,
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

        def _compare_locked() -> list[dict]:
            if record.comparison_methods is not None:
                return record.comparison_methods
            methods = td.compute_method_comparison(
                record.raw_result,
                record.before,
                record.after,
                siamese_loader=rt.get_siamese,
                siamese_checkpoint=rt.siamese_checkpoint_path,
            )
            record.comparison_methods = methods
            return methods

        methods = await asyncio.to_thread(rt.run_serialized, _compare_locked)
        note_tr = await asyncio.to_thread(_official_benchmark_note_tr, rt.results_root)
        return compare_payload(record, methods, official_benchmark_note_tr=note_tr)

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
