"""Layer and comparison PNG rendering helpers for Studio API (zero FastAPI coupling)."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from change_detection.constants import THRESHOLD
from change_detection.visualization import tinycd_demo_images as tdi

if TYPE_CHECKING:
    from studio.backend.runtime import StoredResult


SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
DEFAULT_ALPHA = 0.55
MIN_ALPHA = 0.20
MAX_ALPHA = 0.90
REPORT_PROBABILITY_ALPHA = 0.75
ALLOWED_LAYER_FORMATS = ("blended", "rgba", "report")
PREDICTION_KEYS = {
    "prediction": "prediction",
    "error": "prediction",
    "pixel_diff_prediction": "baseline_prediction",
    "pixel_diff_error": "baseline_prediction",
    "siamese_prediction": "siamese_prediction",
    "siamese_error": "siamese_prediction",
}
REPORT_LAYER_SLUGS = {
    "prediction": "tahmin",
    "error": "hata_analizi",
    "probability": "olasilik",
}


def validate_alpha(alpha: float) -> float:
    if not math.isfinite(alpha) or alpha < MIN_ALPHA or alpha > MAX_ALPHA:
        raise ValueError(f"alpha değeri [{MIN_ALPHA}, {MAX_ALPHA}] aralığında olmalıdır.")
    return float(alpha)


def direction_slug(direction: str) -> str:
    return "t2-t1" if direction == "reverse" else "t1-t2"


def download_filename(record: StoredResult, kind_slug: str) -> str:
    stem = SAFE_FILENAME_RE.sub("_", str(record.scene_id or "yuklenen_cift")).strip("_") or "sahne"
    return f"{stem}_{direction_slug(record.direction)}_{kind_slug}.png"


def render_layer_png(
    record: StoredResult,
    layer: str,
    alpha: float | None,
    *,
    fmt: str = "blended",
) -> bytes:
    if fmt not in ALLOWED_LAYER_FORMATS:
        raise ValueError(f"Desteklenmeyen katman biçimi: {fmt!r}")
    # Cache only the default blend and fixed formats, never round a custom opacity.
    alpha_val = DEFAULT_ALPHA if alpha is None else float(alpha)
    cacheable = fmt != "blended" or alpha_val == DEFAULT_ALPHA
    cache_key = (fmt, layer)
    if cacheable:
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
                threshold=THRESHOLD,
                alpha=REPORT_PROBABILITY_ALPHA,
                title=title,
            )
        else:
            raise ValueError(f"Desteklenmeyen rapor katmanı: {layer!r}")
    elif layer == "probability":
        if fmt == "rgba":
            img = tdi.probability_rgba_overlay(raw["probabilities"])
        else:
            img = tdi.probability_heatmap(
                after, raw["probabilities"], threshold=THRESHOLD, alpha=max(alpha_val, 0.45)
            )
    elif layer == "reference":
        if is_reverse or raw.get("label_mask") is None:
            raise LookupError("reference_layer_unavailable")
        if fmt == "rgba":
            img = tdi.reference_mask_rgba_overlay(raw["label_mask"])
        else:
            img = tdi.reference_mask_overlay(after, raw["label_mask"], alpha=alpha_val)
    else:
        prediction_key = PREDICTION_KEYS.get(layer)
        if prediction_key is None:
            raise ValueError(f"Desteklenmeyen katman türü: {layer!r}")
        prediction = raw.get(prediction_key)
        is_error = layer.endswith("error")
        if prediction is None or (is_error and ref is None):
            if prediction_key == "siamese_prediction":
                raise LookupError("siamese_layer_unavailable")
            raise LookupError("error_layer_unavailable" if is_error else "prediction_layer_unavailable")

        if is_error:
            if fmt == "rgba":
                img = tdi.error_rgba_overlay(prediction, ref, valid_mask=valid_mask, show_fp=full_cov)
            else:
                img = tdi.error_overlay(
                    after, prediction, ref, alpha=alpha_val, valid_mask=valid_mask, show_fp=full_cov
                )
        elif fmt == "rgba":
            img = tdi.prediction_rgba_overlay(prediction)
        else:
            img = tdi.prediction_overlay(after, prediction, alpha=alpha_val)

    data = tdi.png_bytes(img)
    if cacheable:
        record.layer_cache[cache_key] = data
    return data


def render_comparison_png(record: StoredResult) -> bytes:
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
