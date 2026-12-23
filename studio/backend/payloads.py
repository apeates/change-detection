"""Request models, error responses, and JSON payload builders for Studio API."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from change_detection.constants import CHECKPOINT_NAME, EPOCH, THRESHOLD, TILE_SIZE
from change_detection.evaluation.metrics import (
    classify_reference_scoring_state,
    score_prediction,
    summarize_prediction_mask,
)

if TYPE_CHECKING:
    from studio.backend.runtime import StoredResult


ALLOWED_DIRECTIONS = ("forward", "reverse")


class PredictSceneRequest(BaseModel):
    scene_id: str = Field(..., min_length=1, max_length=120)
    direction: str = Field(default="forward", max_length=24)


def error_response(status_code: int, code: str, message_tr: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message_tr": message_tr}},
    )


def safe_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def sanitize_metrics(metrics: dict | None) -> dict | None:
    if metrics is None:
        return None
    return {k: safe_float(v) for k, v in metrics.items()}


def sanitize_counts(counts: dict | None) -> dict | None:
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


def input_order_label(direction: str) -> str:
    return "T2 -> T1" if direction == "reverse" else "T1 -> T2"


def strip_directional_fields(
    counts: dict | None,
    metrics: dict | None,
) -> tuple[dict | None, dict | None]:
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


def _tile_count_for_shape(height: int, width: int, tile_size: int = TILE_SIZE) -> int:
    padded_h = height + ((-height) % tile_size)
    padded_w = width + ((-width) % tile_size)
    return (padded_h // tile_size) * (padded_w // tile_size)


def reference_payload(raw: dict, *, direction: str = "forward") -> dict:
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
        raw_counts, raw_metrics = score_prediction(
            raw["prediction"], ref_mask, label_mask=label_mask, full_coverage=full_coverage
        )
        counts = sanitize_counts(raw_counts)
        metrics = sanitize_metrics(raw_metrics)
        if is_reverse:
            counts, metrics = strip_directional_fields(counts, metrics)
        scoring_state = classify_reference_scoring_state(raw_counts)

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


def result_payload(record: StoredResult) -> dict:
    raw = record.raw_result
    rid = record.result_id
    height, width = raw["prediction"].shape
    is_reverse = record.direction == "reverse"
    ref_info = reference_payload(raw, direction=record.direction)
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
        "input_order": input_order_label(record.direction),
        "title": raw.get("display_title") or raw.get("scene"),
        "before_title": raw.get("before_title", "Önce (T1)"),
        "after_title": raw.get("after_title", "Sonra (T2)"),
        "scene": record.scene_public,
        "image": {
            "width": int(width),
            "height": int(height),
            "tile_size": int(TILE_SIZE),
            "tiles": int(_tile_count_for_shape(height, width)),
        },
        "model": {
            "name": "TinyCD",
            "role": "default_temporal_swap",
            "checkpoint_file": CHECKPOINT_NAME,
            "epoch": int(EPOCH),
            "threshold": float(THRESHOLD),
            "decision": "p > 0.5",
            "default_direction": "T1 -> T2",
            "direction": input_order_label(record.direction),
        },
        "elapsed_seconds": round(float(raw["elapsed"]), 4),
        "summary": summarize_prediction_mask(raw["prediction"], regions=raw.get("regions")),
        "reference": ref_info,
        "available_views": available_views,
        "layers": layers,
        "downloads": downloads,
        "compare_url": f"/api/results/{rid}/compare",
        "comparison_download_url": f"/api/results/{rid}/comparison.png",
    }


def compare_payload(
    record: StoredResult,
    methods: list[dict],
    *,
    official_benchmark_note_tr: str,
) -> dict:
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
        counts = sanitize_counts(m["counts"])
        metrics = sanitize_metrics(m["metrics"])
        if record.direction == "reverse":
            counts, metrics = strip_directional_fields(counts, metrics)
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
        "input_order": input_order_label(record.direction),
        "reference": reference_payload(record.raw_result, direction=record.direction),
        "methods": out_methods,
        "official_benchmark_note_tr": official_benchmark_note_tr,
    }
