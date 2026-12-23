"""Render the TinyCD demo masks and comparison PNGs."""

from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


from change_detection.constants import SEMANTIC_COLORS_RGB


PREDICTION_COLOR = SEMANTIC_COLORS_RGB["prediction"]
EXCLUDED_COLOR = SEMANTIC_COLORS_RGB["excluded"]
COMPARISON_COLORS = (
    ("Doğru yakalanan", SEMANTIC_COLORS_RGB["tp"]),
    ("Kaçırılan", SEMANTIC_COLORS_RGB["fn"]),
    ("Fazladan işaretlenen", SEMANTIC_COLORS_RGB["fp"]),
)
REFERENCE_CLASS_COLORS = (
    ("Kayıp yapı (1)", SEMANTIC_COLORS_RGB["ref_lost"]),
    ("Yeni yapı (2)", SEMANTIC_COLORS_RGB["ref_new"]),
    ("Belirsiz / hariç (255)", EXCLUDED_COLOR),
)
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


def png_bytes(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def mask_png(mask):
    return png_bytes(Image.fromarray(mask.astype(np.uint8) * 255))


def color_overlay(after, layers, alpha=0.55):
    image = Image.fromarray(after)
    result = image.copy()
    for mask, color in layers:
        tint = Image.blend(image, Image.new("RGB", image.size, color), alpha)
        result.paste(tint, mask=Image.fromarray(mask))
    return result


def rgba_color_overlay(shape, layers):
    """Render transparent W x H RGBA overlay pixels with full native layer alpha."""
    if len(shape) != 2:
        raise ValueError("Katman şekli 2 boyutlu (yükseklik, genişlik) olmalıdır.")
    height, width = int(shape[0]), int(shape[1])
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for mask, color in layers:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != (height, width):
            raise ValueError("Maske boyutu katman boyutuyla eşleşmiyor.")
        if mask_arr.any():
            rgba[mask_arr, 0] = int(color[0])
            rgba[mask_arr, 1] = int(color[1])
            rgba[mask_arr, 2] = int(color[2])
            rgba[mask_arr, 3] = 255
    return Image.fromarray(rgba, mode="RGBA")


def prediction_overlay(after, prediction, alpha=0.55):
    return color_overlay(after, [(prediction, PREDICTION_COLOR)], alpha=alpha)


def prediction_rgba_overlay(prediction):
    """Render a raw W x H RGBA prediction layer without T2 background."""
    pred = np.asarray(prediction, dtype=bool)
    if pred.ndim != 2:
        raise ValueError("Tahmin maskesi 2 boyutlu olmalıdır.")
    return rgba_color_overlay(pred.shape, [(pred, PREDICTION_COLOR)])


def _reference_mask_layers(label_mask):
    labels = np.asarray(label_mask, dtype=np.uint8)
    if labels.ndim != 2:
        raise ValueError("Referans maskesi 2 boyutlu olmalıdır.")
    return (
        (labels == 1, REFERENCE_CLASS_COLORS[0][1]),
        (labels == 2, REFERENCE_CLASS_COLORS[1][1]),
        (labels == 255, REFERENCE_CLASS_COLORS[2][1]),
    )


def reference_mask_overlay(after, label_mask, alpha=0.55):
    """Overlay a {0, 1, 2, 255} manual reference mask onto an RGB image."""
    labels = np.asarray(label_mask, dtype=np.uint8)
    if after.shape[:2] != labels.shape:
        raise ValueError("Görüntü ve referans maskesi boyutları eşleşmiyor.")
    return color_overlay(after, _reference_mask_layers(labels), alpha=alpha)


def reference_mask_rgba_overlay(label_mask):
    """Render a raw W x H RGBA {0, 1, 2, 255} reference layer without T2 background."""
    labels = np.asarray(label_mask, dtype=np.uint8)
    return rgba_color_overlay(labels.shape, _reference_mask_layers(labels))


def _error_mask_layers(prediction, reference, *, valid_mask=None, show_fp=True):
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    if pred.ndim != 2 or pred.shape != ref.shape:
        raise ValueError("Tahmin ve referans boyutları eşleşmiyor.")
    if valid_mask is None:
        valid = np.ones(pred.shape, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != pred.shape:
            raise ValueError("Geçerlilik maskesi boyutları eşleşmiyor.")
    layers = [
        (pred & ref & valid, COMPARISON_COLORS[0][1]),
        (~pred & ref & valid, COMPARISON_COLORS[1][1]),
    ]
    if show_fp:
        layers.append((pred & ~ref & valid, COMPARISON_COLORS[2][1]))
    excluded = ~valid
    if excluded.any():
        layers.append((excluded, EXCLUDED_COLOR))
    return layers


def error_overlay(after, prediction, reference, alpha=0.55, valid_mask=None, show_fp=True):
    if after.shape[:2] != prediction.shape or prediction.shape != reference.shape:
        raise ValueError("Görüntü, tahmin ve referans boyutları eşleşmiyor.")
    layers = _error_mask_layers(prediction, reference, valid_mask=valid_mask, show_fp=show_fp)
    return color_overlay(after, layers, alpha=alpha)


def error_rgba_overlay(prediction, reference, *, valid_mask=None, show_fp=True):
    """Render a raw W x H RGBA error-analysis layer without T2 background."""
    pred = np.asarray(prediction, dtype=bool)
    layers = _error_mask_layers(pred, reference, valid_mask=valid_mask, show_fp=show_fp)
    return rgba_color_overlay(pred.shape, layers)


def error_legend_items(*, show_fp=True, has_excluded=False):
    """Return consistent (label, rgb) legend entries for error overlays and PNG exports."""
    items = [COMPARISON_COLORS[0], COMPARISON_COLORS[1]]
    if show_fp:
        items.append(COMPARISON_COLORS[2])
    if has_excluded:
        items.append(("Belirsiz / hariç (255)", EXCLUDED_COLOR))
    return tuple(items)


def error_legend_caption(*, show_fp=True, has_excluded=False):
    """Return consistent Turkish caption text matching ``error_legend_items``."""
    parts = ["Yeşil: doğru yakalanan", "Mor: kaçırılan"]
    if show_fp:
        parts.append("Turuncu: fazladan işaretlenen")
    if has_excluded:
        parts.append("Sarı: belirsiz / değerlendirme dışı (255)")
    return "Renkler · " + " · ".join(parts)


def _measure_text(draw, text, font):
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def _fit_text(draw, text, max_width, start_size, min_size=11):
    """Pick the largest font size in [min_size, start_size] that fits within max_width; ellipsize if still wider."""
    for size in range(start_size, min_size - 1, -1):
        font = ImageFont.truetype(str(FONT), size)
        w, h = _measure_text(draw, text, font)
        if w <= max_width:
            return text, font, w, h
    font = ImageFont.truetype(str(FONT), min_size)
    ellipsis = "…"
    trimmed = text
    while trimmed and _measure_text(draw, trimmed + ellipsis, font)[0] > max_width:
        trimmed = trimmed[:-1]
    final_text = (trimmed + ellipsis) if trimmed else ellipsis
    w, h = _measure_text(draw, final_text, font)
    return final_text, font, w, h


def _layout_comparison_footer(width, title_text, legend_items):
    """Compute non-clipping heading and wrapped legend positions using measured text boxes."""
    probe = ImageDraw.Draw(Image.new("RGB", (max(1, width), 1)))
    margin = min(24, max(6, width // 16))
    avail_w = max(16, width - 2 * margin)

    heading_start = 27 if width >= 900 else (23 if width >= 600 else 18)
    fitted_title, heading_font, title_w, title_h = _fit_text(
        probe, title_text, avail_w, heading_start, min_size=10
    )

    legend_start = 21 if (width >= 900 and len(legend_items) <= 3) else (17 if width >= 640 else 14)
    legend_font = None
    rows = None
    swatch = 18 if width >= 480 else 12
    swatch_gap = 8 if width >= 480 else 5
    item_gap = 20 if width >= 480 else 10

    for size in range(legend_start, 9, -1):
        cand_font = ImageFont.truetype(str(FONT), size)
        cur_rows = [[]]
        cur_x = margin
        fits_single = True
        for label, color in legend_items:
            lbl_text, _, tw, th = _fit_text(probe, label, max(12, avail_w - swatch - swatch_gap), size, min_size=size)
            item_w = swatch + swatch_gap + tw
            if cur_rows[-1] and (cur_x + item_w > width - margin):
                fits_single = False
                cur_rows.append([])
                cur_x = margin
            cur_rows[-1].append((cur_x, lbl_text, color, tw, th, item_w))
            cur_x += item_w + item_gap
        legend_font = cand_font
        rows = cur_rows
        if fits_single or size == 10:
            break

    title_y = 14 if width >= 400 else 8
    legend_start_y = max(56 if width >= 400 else 28, title_y + title_h + (16 if width >= 400 else 8))
    row_h = max(swatch, max((it[4] for row in rows for it in row), default=14)) + (10 if width >= 400 else 6)
    footer_h = max(110, legend_start_y + len(rows) * row_h + (10 if width >= 400 else 6))
    return {
        "margin": margin,
        "footer_height": footer_h,
        "title_text": fitted_title,
        "title_font": heading_font,
        "title_pos": (margin, title_y),
        "title_width": title_w,
        "legend_font": legend_font,
        "swatch": swatch,
        "swatch_gap": swatch_gap,
        "legend_start_y": legend_start_y,
        "row_height": row_h,
        "rows": rows,
    }


def prediction_report_image(after, prediction, *, title, alpha=0.55):
    """Render full-resolution W x H prediction overlay with a non-overlapping legend footer below."""
    overlay = prediction_overlay(after, prediction, alpha=alpha)
    width, height = overlay.size
    legend_items = (("Değişim tahmini (TinyCD, p > 0,5)", PREDICTION_COLOR),)
    heading_label = f"{title} · Değişim tahmini"
    layout = _layout_comparison_footer(width, heading_label, legend_items)

    canvas = Image.new("RGB", (width, height + layout["footer_height"]), (15, 23, 42))
    canvas.paste(overlay, (0, 0))
    draw = ImageDraw.Draw(canvas)
    tx, ty = layout["title_pos"]
    draw.text((tx, height + ty), layout["title_text"], font=layout["title_font"], fill="white")

    swatch = layout["swatch"]
    swatch_gap = layout["swatch_gap"]
    for row_idx, row in enumerate(layout["rows"]):
        ry = height + layout["legend_start_y"] + row_idx * layout["row_height"]
        for x, lbl_text, color, _tw, th, _iw in row:
            draw.rounded_rectangle((x, ry, x + swatch, ry + swatch), radius=3, fill=color)
            text_y = ry + max(0, (swatch - th) // 2) - 1
            draw.text(
                (x + swatch + swatch_gap, text_y),
                lbl_text,
                font=layout["legend_font"],
                fill=(226, 232, 240),
            )
    return canvas


def comparison_image(
    after,
    prediction,
    reference,
    scene,
    alpha=0.55,
    valid_mask=None,
    show_fp=True,
    title=None,
):
    overlay = error_overlay(after, prediction, reference, alpha=alpha, valid_mask=valid_mask, show_fp=show_fp)
    width, height = overlay.size
    has_excluded = valid_mask is not None and bool((~np.asarray(valid_mask, dtype=bool)).any())
    legend_items = error_legend_items(show_fp=show_fp, has_excluded=has_excluded)
    heading_label = f"{title or scene} · Bina değişimi"
    layout = _layout_comparison_footer(width, heading_label, legend_items)

    canvas = Image.new("RGB", (width, height + layout["footer_height"]), (15, 23, 42))
    canvas.paste(overlay, (0, 0))
    draw = ImageDraw.Draw(canvas)
    tx, ty = layout["title_pos"]
    draw.text((tx, height + ty), layout["title_text"], font=layout["title_font"], fill="white")

    swatch = layout["swatch"]
    swatch_gap = layout["swatch_gap"]
    for row_idx, row in enumerate(layout["rows"]):
        ry = height + layout["legend_start_y"] + row_idx * layout["row_height"]
        for x, lbl_text, color, _tw, th, _iw in row:
            draw.rounded_rectangle((x, ry, x + swatch, ry + swatch), radius=3, fill=color)
            text_y = ry + max(0, (swatch - th) // 2) - 1
            draw.text((x + swatch + swatch_gap, text_y), lbl_text, font=layout["legend_font"], fill=(226, 232, 240))
    return canvas


def _probability_heat_and_weight(probabilities):
    probs = np.clip(np.asarray(probabilities, dtype=np.float32), 0.0, 1.0)
    if probs.ndim != 2:
        raise ValueError("Olasılık haritası 2 boyutlu olmalıdır.")
    cmap = matplotlib.colormaps["inferno"]
    heat_rgb = (cmap(probs)[..., :3] * 255.0).astype(np.float32)
    # Keep near-zero background crisp while highlighting uncertain and changed regions.
    weight = np.clip((probs - 0.05) / 0.45, 0.0, 1.0).astype(np.float32)
    return heat_rgb, weight, cmap


def probability_rgba_overlay(probabilities):
    """Render a raw W x H RGBA probability layer without T2 background or embedded colorbar."""
    heat_rgb, weight, _cmap = _probability_heat_and_weight(probabilities)
    rgba = np.empty((heat_rgb.shape[0], heat_rgb.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = np.rint(heat_rgb).clip(0, 255).astype(np.uint8)
    rgba[..., 3] = np.rint(weight * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def probability_heatmap(after, probabilities, threshold=0.5, alpha=0.75, *, title=None):
    if after.shape[:2] != probabilities.shape:
        raise ValueError("Görüntü ve olasılık haritası boyutları eşleşmiyor.")
    heat_rgb, weight, cmap = _probability_heat_and_weight(probabilities)
    base = after.astype(np.float32)
    blend = weight[..., None] * float(alpha)
    blended = np.rint(base * (1.0 - blend) + heat_rgb * blend).clip(0, 255).astype(np.uint8)
    overlay = Image.fromarray(blended)

    width, height = overlay.size
    bar_height = 104
    margin = min(24, max(6, width // 16))
    avail_w = max(16, width - 2 * margin)

    canvas = Image.new("RGB", (width, height + bar_height), (15, 23, 42))
    canvas.paste(overlay, (0, 0))
    draw = ImageDraw.Draw(canvas)
    threshold_text = f"{threshold:.2f}".replace(".", ",")
    raw_heading = (
        f"{title} · Olasılık (p) · Eşik {threshold_text}"
        if title
        else f"Değişim Olasılığı (p) · Eşik {threshold_text}"
    )
    heading_text, heading_font, _hw, _hh = _fit_text(
        draw, raw_heading, avail_w, 24 if width >= 520 else 16, min_size=9
    )
    draw.text((margin, height + 12), heading_text, font=heading_font, fill="white")

    bar_x0, bar_x1 = margin, max(margin + 12, width - margin)
    bar_y0, bar_y1 = height + 50, height + 72
    gradient = np.linspace(0.0, 1.0, bar_x1 - bar_x0, dtype=np.float32)
    grad_rgb = (cmap(gradient)[:, :3] * 255.0).astype(np.uint8)[None, :, :]
    grad_img = Image.fromarray(np.repeat(grad_rgb, bar_y1 - bar_y0, axis=0))
    canvas.paste(grad_img, (bar_x0, bar_y0))

    marker_x = int(round(bar_x0 + np.clip(threshold, 0.0, 1.0) * (bar_x1 - bar_x0)))
    draw.line((marker_x, bar_y0 - 4, marker_x, bar_y1 + 4), fill=(56, 189, 248), width=3)

    label_size = 19 if width >= 460 else (13 if width >= 200 else 9)
    label_font = ImageFont.truetype(str(FONT), label_size)
    draw.text((bar_x0, bar_y1 + 6), "0,00", font=label_font, fill=(203, 213, 225))
    one_w, _ = _measure_text(draw, "1,00", label_font)
    draw.text((max(bar_x0, bar_x1 - one_w), bar_y1 + 6), "1,00", font=label_font, fill=(203, 213, 225))
    if width >= 220:
        mid_label = f"eşik {threshold_text}"
        mid_w, _ = _measure_text(draw, mid_label, label_font)
        zero_w, _ = _measure_text(draw, "0,00", label_font)
        mid_x = max(bar_x0 + zero_w + 8, min(bar_x1 - one_w - mid_w - 8, marker_x - mid_w // 2))
        if mid_x + mid_w <= bar_x1 - one_w - 4:
            draw.text((mid_x, bar_y1 + 6), mid_label, font=label_font, fill=(56, 189, 248))
    return canvas


def triptych_comparison_image(
    before,
    after,
    prediction,
    *,
    title,
    before_title="Önce (T1)",
    after_title="Sonra (T2)",
    prediction_title="TinyCD Tahmini (p > 0,5)",
    reference=None,
    valid_mask=None,
    show_fp=True,
    alpha=0.55,
    max_panel_edge=720,
):
    """Render a single clean horizontal comparison PNG (Before | After | Prediction [+ Error]).

    Works both with and without reference masks, preserves aspect ratio, never invents dates,
    and preserves all scientific color semantics.
    """
    before_img = Image.fromarray(np.asarray(before, dtype=np.uint8), mode="RGB")
    after_img = Image.fromarray(np.asarray(after, dtype=np.uint8), mode="RGB")
    pred_img = prediction_overlay(after, prediction, alpha=alpha)
    panels = [
        (before_title, before_img),
        (after_title, after_img),
        (prediction_title, pred_img),
    ]
    legend_items = [("Değişim tahmini (TinyCD)", PREDICTION_COLOR)]
    if reference is not None:
        err_img = error_overlay(
            after, prediction, reference, alpha=alpha, valid_mask=valid_mask, show_fp=show_fp
        )
        panels.append(("Hata Analizi", err_img))
        has_excluded = valid_mask is not None and bool((~np.asarray(valid_mask, dtype=bool)).any())
        legend_items.extend(error_legend_items(show_fp=show_fp, has_excluded=has_excluded))

    orig_w, orig_h = before_img.size
    longest = max(orig_w, orig_h)
    if longest > max_panel_edge:
        scale = max_panel_edge / float(longest)
        panel_w = max(1, int(round(orig_w * scale)))
        panel_h = max(1, int(round(orig_h * scale)))
        panels = [
            (lbl, img.resize((panel_w, panel_h), Image.Resampling.LANCZOS))
            for lbl, img in panels
        ]
    else:
        panel_w, panel_h = orig_w, orig_h

    gap = 10 if panel_w >= 200 else 4
    margin = 16 if panel_w >= 200 else 6
    panel_hdr_h = 30 if panel_w >= 200 else 20
    total_w = margin * 2 + len(panels) * panel_w + (len(panels) - 1) * gap

    layout = _layout_comparison_footer(total_w, str(title), legend_items)
    header_h = 46 if total_w >= 500 else 32
    footer_h = max(62, layout["footer_height"] - (32 if total_w >= 500 else 14))
    total_h = header_h + panel_hdr_h + panel_h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (17, 19, 23))
    draw = ImageDraw.Draw(canvas)

    # Top title bar
    top_text, top_font, _tw, th = _fit_text(
        draw, str(title), max(24, total_w - 2 * margin), 22 if total_w >= 700 else 16, min_size=10
    )
    draw.text((margin, max(6, (header_h - th) // 2)), top_text, font=top_font, fill=(243, 245, 248))

    # Panels + per-panel labels
    img_y = header_h + panel_hdr_h
    for idx, (panel_lbl, panel_img) in enumerate(panels):
        px = margin + idx * (panel_w + gap)
        lbl_text, lbl_font, _lw, lh = _fit_text(
            draw, panel_lbl, max(16, panel_w - 4), 15 if panel_w >= 260 else 11, min_size=9
        )
        draw.text((px, header_h + max(2, (panel_hdr_h - lh) // 2)), lbl_text, font=lbl_font, fill=(163, 172, 185))
        canvas.paste(panel_img, (px, img_y))

    # Bottom legend bar
    swatch = layout["swatch"]
    swatch_gap = layout["swatch_gap"]
    legend_top = img_y + panel_h + (14 if total_w >= 500 else 8)
    for row_idx, row in enumerate(layout["rows"]):
        ry = legend_top + row_idx * layout["row_height"]
        for x, lbl_text, color, _tw, lth, _iw in row:
            draw.rounded_rectangle((x, ry, x + swatch, ry + swatch), radius=3, fill=color)
            text_y = ry + max(0, (swatch - lth) // 2) - 1
            draw.text((x + swatch + swatch_gap, text_y), lbl_text, font=layout["legend_font"], fill=(226, 232, 240))
    return canvas
