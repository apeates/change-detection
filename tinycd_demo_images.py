"""Render the TinyCD demo masks and comparison PNGs."""

from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PREDICTION_COLOR = (56, 189, 248)
EXCLUDED_COLOR = (245, 158, 11)
COMPARISON_COLORS = (
    ("Doğru yakalanan", (34, 197, 94)),
    ("Kaçırılan", (168, 85, 247)),
    ("Fazladan işaretlenen", (249, 115, 22)),
)
REFERENCE_CLASS_COLORS = (
    ("Kayıp yapı (1)", (239, 68, 68)),
    ("Yeni yapı (2)", (6, 182, 212)),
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


def prediction_overlay(after, prediction, alpha=0.55):
    return color_overlay(after, [(prediction, PREDICTION_COLOR)], alpha=alpha)


def reference_mask_overlay(after, label_mask, alpha=0.55):
    """Overlay a {0, 1, 2, 255} manual reference mask onto an RGB image."""
    labels = np.asarray(label_mask, dtype=np.uint8)
    if after.shape[:2] != labels.shape:
        raise ValueError("Görüntü ve referans maskesi boyutları eşleşmiyor.")
    layers = (
        (labels == 1, REFERENCE_CLASS_COLORS[0][1]),
        (labels == 2, REFERENCE_CLASS_COLORS[1][1]),
        (labels == 255, REFERENCE_CLASS_COLORS[2][1]),
    )
    return color_overlay(after, layers, alpha=alpha)


def error_overlay(after, prediction, reference, alpha=0.55, valid_mask=None, show_fp=True):
    if after.shape[:2] != prediction.shape or prediction.shape != reference.shape:
        raise ValueError("Görüntü, tahmin ve referans boyutları eşleşmiyor.")
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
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
    return color_overlay(after, layers, alpha=alpha)


def comparison_image(after, prediction, reference, scene, alpha=0.55, valid_mask=None, show_fp=True):
    overlay = error_overlay(after, prediction, reference, alpha=alpha, valid_mask=valid_mask, show_fp=show_fp)
    width, height = overlay.size
    canvas = Image.new("RGB", (width, height + 110), (15, 23, 42))
    canvas.paste(overlay, (0, 0))
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.truetype(str(FONT), 25 if width < 900 else 27)
    legend_items = [COMPARISON_COLORS[0], COMPARISON_COLORS[1]]
    if show_fp:
        legend_items.append(COMPARISON_COLORS[2])
    if valid_mask is not None and (~np.asarray(valid_mask, dtype=bool)).any():
        legend_items.append(("Hariç (255)", EXCLUDED_COLOR))
    font_size = 16 if (len(legend_items) >= 4 or width < 800) else 21
    legend = ImageFont.truetype(str(FONT), font_size)
    draw.text((24, height + 14), f"{scene} · Bina değişimi", font=heading, fill="white")
    step = max(145, (width - 48) // len(legend_items))
    for idx, (label, color) in enumerate(legend_items):
        x = 24 + idx * step
        draw.rounded_rectangle((x, height + 65, x + 19, height + 84), radius=4, fill=color)
        draw.text((x + 28, height + 63), label, font=legend, fill=(226, 232, 240))
    return canvas


def probability_heatmap(after, probabilities, threshold=0.5, alpha=0.75):
    if after.shape[:2] != probabilities.shape:
        raise ValueError("Görüntü ve olasılık haritası boyutları eşleşmiyor.")
    probs = np.clip(probabilities, 0.0, 1.0)
    cmap = matplotlib.colormaps["inferno"]
    heat_rgb = (cmap(probs)[..., :3] * 255.0).astype(np.float32)
    base = after.astype(np.float32)
    # Keep near-zero background crisp while highlighting uncertain and changed regions.
    blend = np.clip((probs - 0.05) / 0.45, 0.0, 1.0)[..., None] * float(alpha)
    blended = np.rint(base * (1.0 - blend) + heat_rgb * blend).clip(0, 255).astype(np.uint8)
    overlay = Image.fromarray(blended)

    width, height = overlay.size
    bar_height = 104
    canvas = Image.new("RGB", (width, height + bar_height), (15, 23, 42))
    canvas.paste(overlay, (0, 0))
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.truetype(str(FONT), 24)
    label_font = ImageFont.truetype(str(FONT), 19)
    threshold_text = f"{threshold:.2f}".replace(".", ",")
    draw.text((24, height + 12), f"Değişim Olasılığı (p) · Eşik {threshold_text}", font=heading, fill="white")

    bar_x0, bar_x1 = 24, width - 24
    bar_y0, bar_y1 = height + 50, height + 72
    gradient = np.linspace(0.0, 1.0, bar_x1 - bar_x0, dtype=np.float32)
    grad_rgb = (cmap(gradient)[:, :3] * 255.0).astype(np.uint8)[None, :, :]
    grad_img = Image.fromarray(np.repeat(grad_rgb, bar_y1 - bar_y0, axis=0))
    canvas.paste(grad_img, (bar_x0, bar_y0))

    marker_x = int(round(bar_x0 + np.clip(threshold, 0.0, 1.0) * (bar_x1 - bar_x0)))
    draw.line((marker_x, bar_y0 - 4, marker_x, bar_y1 + 4), fill=(56, 189, 248), width=3)
    draw.text((bar_x0, bar_y1 + 6), "0,00", font=label_font, fill=(203, 213, 225))
    draw.text((max(bar_x0 + 60, min(bar_x1 - 110, marker_x - 24)), bar_y1 + 6),
              f"eşik {threshold_text}", font=label_font, fill=(56, 189, 248))
    draw.text((bar_x1 - 46, bar_y1 + 6), "1,00", font=label_font, fill=(203, 213, 225))
    return canvas
