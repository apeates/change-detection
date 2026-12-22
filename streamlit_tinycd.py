"""Run the local Turkish TinyCD demonstration."""

import json
import os
from pathlib import Path
import random
from time import perf_counter

import streamlit as st

from baseline_diff import predict_change
from levir_data import DEFAULT_DATA_ROOT, OFFICIAL_COUNTS
import stage25b_loss_eval as s25b
import tinycd_demo
from tinycd_demo import (
    DEMO_SCENES, TEST_DEMO_SCENES, THRESHOLD, count_regions,
    load_demo_image, load_model, load_multiclass_reference,
    load_siamese_model, predict_probabilities, predict_siamese_scene,
    score_prediction, tile_count_for_shape,
)
from tinycd_demo_images import (
    comparison_image, error_legend_caption, error_overlay, mask_png, png_bytes,
    prediction_overlay, probability_heatmap, reference_mask_overlay,
)


TEST_RESULT = (
    "LEVIR-CD resmi test F1'i · TinyCD %90,42 · IoU %82,51 · "
    "Precision %91,86 · Recall %89,03 · karar eşiği p > 0,5"
)
COMPARISON_TEST_SUMMARY = (
    "LEVIR-CD resmi test F1'i (128 çift) · Piksel Farkı %10,22 · "
    "Siamese U-Net %77,64 · TinyCD %90,42"
)
PIXEL_BASELINE_THRESHOLD = 30
MIN_REGION_PIXELS = 16
SENSITIVITY_OVERLAPS = frozenset(("test_9.png", "test_19.png"))
CUSTOM_MANIFEST = Path(__file__).resolve().parent / "custom_scenes.json"
CUSTOM_SCENES_ROOT = Path(
    os.environ.get(
        "CUSTOM_SCENES_ROOT",
        Path(__file__).resolve().parent / "artifacts" / "custom_scenes",
    )
)
STAGE25B_MANIFEST = Path(__file__).resolve().parent / "stage25b_loss_eval.json"
STAGE25B_LABELS_ROOT = Path(
    os.environ.get(
        "STAGE25B_LABELS_ROOT",
        Path(__file__).resolve().parent / "runs" / "stage25" / "labels",
    )
)
ALL_CATEGORIES_LABEL = "Tüm kategoriler"
PREPARE_CUSTOM_CMD = (
    "MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl "
    ".venv/bin/python prepare_custom_scenes.py"
)
SPLIT_LABELS = {
    "val": f"Doğrulama ({OFFICIAL_COUNTS['val']})",
    "test": f"Test ({OFFICIAL_COUNTS['test']})",
    "custom": "LEVIR dışı örnekler",
}
SCENE_NOTES = {
    "val_56.png": "Temiz örnek",
    "val_39.png": "Zorlu / yoğun",
    "test_102.png": "Yüksek doğruluk",
    "test_18.png": "Hata analizi",
    "test_108.png": "Değişim yok (0 yanlış alarm)",
}
VIEW_MODES_WITH_REF = (
    "Hata Analizi",
    "Tahmin Katmanı",
    "Olasılık Haritası",
    "Yöntem Kıyası",
)
VIEW_MODES_WITH_MANUAL_REF = (
    "Hata Analizi",
    "Tahmin Katmanı",
    "Olasılık Haritası",
    "Referans Maskesi",
    "Yöntem Kıyası",
)
VIEW_MODES_NO_REF = (
    "Tahmin Katmanı",
    "Olasılık Haritası",
    "Yöntem Kıyası",
)


def fmt_pct(value):
    return f"%{value * 100:.2f}".replace(".", ",")


def fmt_int(value):
    return f"{int(value):,}".replace(",", ".")


def fmt_float(value):
    return f"{value:.2f}".replace(".", ",")


def fmt_extent(ground_extent_m):
    parts = []
    for value in ground_extent_m:
        numeric = float(value)
        text = f"{numeric:.0f}" if numeric.is_integer() else f"{numeric:.1f}".replace(".", ",")
        parts.append(text)
    return " x ".join(parts) + " m"


def load_custom_scenes():
    try:
        return s25b.load_external_demo_scenes(
            custom_manifest_path=CUSTOM_MANIFEST,
            custom_root=CUSTOM_SCENES_ROOT,
            stage25b_manifest_path=STAGE25B_MANIFEST,
            labels_root=STAGE25B_LABELS_ROOT,
        )
    except (OSError, ValueError):
        return ()


def available_splits(custom_scenes=()):
    splits = []
    for split in ("val", "test"):
        directory = DEFAULT_DATA_ROOT / split
        if (directory / "A").is_dir() and (directory / "B").is_dir():
            splits.append(split)
    if custom_scenes:
        splits.append("custom")
    return tuple(splits) or ("val",)


def scenes_for_split(split):
    featured = DEMO_SCENES if split == "val" else TEST_DEMO_SCENES
    all_scenes = tuple(f"{split}_{index}.png" for index in range(1, OFFICIAL_COUNTS[split] + 1))
    directory = DEFAULT_DATA_ROOT / split / "A"
    existing = {name for name in all_scenes if (directory / name).is_file()}
    ordered = [name for name in featured if name in existing]
    ordered.extend(name for name in all_scenes if name in existing and name not in ordered)
    return tuple(ordered) or featured


def format_scene_name(name):
    stem = Path(name).stem
    note = SCENE_NOTES.get(name)
    return f"{stem} · {note}" if note else stem


def format_custom_scene_name(scene):
    return scene["display_name_tr"]


@st.cache_resource(show_spinner=False)
def _cached_demo_model(checkpoint_path, expected_sha256):
    model, metadata = load_model(Path(checkpoint_path))
    if metadata["sha256"] != expected_sha256:
        raise ValueError(
            f"{checkpoint_path}: SHA-256 {metadata['sha256']} (expected {expected_sha256})"
        )
    return model


def demo_model():
    checkpoint_path = tinycd_demo.ARTIFACTS / tinycd_demo.CHECKPOINT_NAME
    return _cached_demo_model(str(checkpoint_path), tinycd_demo.CHECKPOINT_SHA256)


@st.cache_resource(show_spinner=False)
def demo_siamese_model(checkpoint_path):
    model, _ = tinycd_demo.load_siamese_model(Path(checkpoint_path))
    return model


def clear_scene_result():
    st.session_state.pop("scene_result", None)


def pick_random_validation_scene(scenes, state_key):
    current = st.session_state.get(state_key, scenes[0])
    candidates = [name for name in scenes if name != current]
    if not candidates:
        return
    st.session_state[state_key] = random.choice(candidates)
    clear_scene_result()


def make_scene_result(
    split,
    sample,
    before,
    after,
    *,
    has_reference=True,
    reference_path=None,
    reference_expected_sha256=None,
    multiclass_reference=False,
    reference_coverage="full_frame",
    reference_reviewed=True,
    reference_scope_note_tr="",
    display_title=None,
    before_title="Önce (T1)",
    after_title="Sonra (T2)",
):
    started = perf_counter()
    probabilities = predict_probabilities(demo_model(), before, after)
    elapsed = perf_counter() - started
    prediction = probabilities > THRESHOLD
    scene = Path(sample).stem
    full_coverage = (not multiclass_reference) or (reference_coverage == "full_frame")
    result = {
        "key": f"{split}/{sample}",
        "split": split,
        "scene": scene,
        "display_title": display_title or scene,
        "sample": sample,
        "before_title": before_title,
        "after_title": after_title,
        "probabilities": probabilities,
        "prediction": prediction,
        "mask_png": mask_png(prediction),
        "regions": count_regions(prediction, min_pixels=MIN_REGION_PIXELS),
        "elapsed": elapsed,
        "baseline_prediction": predict_change(before, after, PIXEL_BASELINE_THRESHOLD),
        "label_mask": None,
        "valid_mask": None,
        "reference_coverage": reference_coverage if has_reference else "none",
        "full_coverage": bool(full_coverage),
        "reference_reviewed": bool(reference_reviewed),
        "is_manual_external_ref": bool(multiclass_reference),
        "reference_scope_note_tr": reference_scope_note_tr,
    }
    if has_reference:
        resolved_ref = Path(reference_path) if reference_path is not None else (DEFAULT_DATA_ROOT / split / "label" / sample)
        try:
            if multiclass_reference:
                label_mask = load_multiclass_reference(
                    resolved_ref,
                    expected_shape=before.shape[:2],
                    expected_sha256=reference_expected_sha256,
                )
                result["label_mask"] = label_mask
                result["reference"] = (label_mask == 1) | (label_mask == 2)
                result["valid_mask"] = label_mask != 255
            else:
                ref = load_demo_image(resolved_ref, "L") >= 128
                if ref.shape != before.shape[:2]:
                    raise ValueError(
                        f"Referans boyutu {ref.shape} görüntü boyutu {before.shape[:2]} ile uyuşmuyor."
                    )
                result["reference"] = ref
                result["valid_mask"] = None
        except (OSError, ValueError) as error:
            result["reference"] = None
            result["label_mask"] = None
            result["valid_mask"] = None
            result["reference_error"] = (
                f"Referans maskesi doğrulanamadı ({resolved_ref}): {error} "
                "Karşılaştırma ve metrikler durduruldu; yalnızca tahmin gösteriliyor."
            )
    else:
        result["reference"] = None
    return result


def ensure_siamese_prediction(result, before, after):
    if "siamese_status" in result:
        return
    checkpoint = Path(tinycd_demo.SIAMESE_CHECKPOINT)
    try:
        with st.spinner("Siamese U-Net tahmini hesaplanıyor…"):
            model = demo_siamese_model(str(checkpoint))
            started = perf_counter()
            prediction = tinycd_demo.predict_siamese_scene(model, before, after)
            result["siamese_elapsed"] = perf_counter() - started
            result["siamese_prediction"] = prediction
            result["siamese_status"] = "ready"
    except FileNotFoundError:
        result["siamese_prediction"] = None
        result["siamese_status"] = "missing"
        result["siamese_message"] = (
            f"Siamese U-Net ağırlığı bulunamadı. Beklenen yerel dosya yolu: {checkpoint}"
        )
    except (OSError, ValueError, RuntimeError) as error:
        result["siamese_prediction"] = None
        result["siamese_status"] = "invalid"
        result["siamese_message"] = f"Siamese U-Net ağırlığı doğrulanamadı: {error}"


def _score_mask(prediction, reference, label_mask=None, full_coverage=True):
    return score_prediction(
        prediction, reference, label_mask=label_mask, full_coverage=full_coverage
    )


def fmt_pct_opt(value):
    return "Tanımsız" if value is None else fmt_pct(value)


def render_metrics(
    prediction,
    reference,
    regions,
    elapsed,
    *,
    label_mask=None,
    full_coverage=True,
    reference_coverage="full_frame",
    is_manual_external_ref=False,
):
    height, width = prediction.shape
    tile_count = tile_count_for_shape(height, width)
    changed_pct = float(prediction.mean())

    if reference is not None:
        counts, metrics = _score_mask(
            prediction, reference, label_mask=label_mask, full_coverage=full_coverage
        )
        excluded = int(counts.get("excluded_pixels", 0))
        if counts.get("all_excluded"):
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "Referans Durumu",
                "Değerlendirilemez",
                f"Tümü değerlendirme dışı (255: {fmt_int(excluded)} px)",
                delta_color="off", delta_arrow="off", border=True,
            )
            col2.metric(
                "Görüntü Boyutu",
                f"{fmt_int(width)} x {fmt_int(height)} px",
                f"Geçerli piksel: 0 px",
                delta_color="off", delta_arrow="off", border=True,
            )
            col3.metric(
                "En az 16 piksellik değişim bölgeleri",
                fmt_int(regions["count"]),
                f"Toplam tahmin alanı: {fmt_pct(changed_pct)} ({fmt_int(regions['total_pixels'])} px)",
                delta_color="off", delta_arrow="off", border=True,
            )
            col4.metric(
                "Çıkarım Süresi",
                f"{fmt_float(elapsed)} sn",
                f"CPU · float32 · {fmt_int(tile_count)} parça",
                delta_color="off", delta_arrow="off", border=True,
            )
            return

        if not full_coverage:
            cov_note = (
                "Kapsamı belirsiz referans (FP/F1 kapalı)"
                if reference_coverage == "unknown"
                else "Kısmi referans (FP/F1 kapalı)"
            )
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "Etiketli Değişim Recall",
                fmt_pct_opt(metrics["Recall"]),
                cov_note,
                delta_color="off", delta_arrow="off", border=True,
            )
            col2.metric(
                "Görüntü Boyutu",
                f"{fmt_int(width)} x {fmt_int(height)} px",
                f"Hariç (255): {fmt_int(excluded)} px" if excluded else f"{fmt_int(tile_count)} parça (256 x 256)",
                delta_color="off", delta_arrow="off", border=True,
            )
            col3.metric(
                "En az 16 piksellik değişim bölgeleri",
                fmt_int(regions["count"]),
                f"Toplam tahmin alanı: {fmt_pct(changed_pct)} ({fmt_int(regions['total_pixels'])} px)",
                delta_color="off", delta_arrow="off", border=True,
            )
            col4.metric(
                "Çıkarım Süresi",
                f"{fmt_float(elapsed)} sn",
                f"CPU · float32 · {fmt_int(tile_count)} parça",
                delta_color="off", delta_arrow="off", border=True,
            )
            return

        col1, col2, col3, col4 = st.columns(4)
        has_change = int(counts.get("change_pixels", 0)) > 0
        if not has_change:
            fp = counts["fp"]
            col1.metric("Sahne Durumu", "Değişim yok",
                        "0 yanlış alarm" if fp == 0 else f"{fmt_int(fp)} px yanlış alarm",
                        delta_color="normal" if fp == 0 else "inverse",
                        delta_arrow="off", border=True)
            col2.metric("Referans Değişim", "0 px", f"Tahmin: {fmt_int(regions['total_pixels'])} px",
                        delta_color="off", delta_arrow="off", border=True)
        else:
            f1_label = "Sahne F1 (manuel ref.)" if is_manual_external_ref else "Sahne F1"
            iou_delta = f"IoU {fmt_pct_opt(metrics['IoU'])}"
            if excluded:
                iou_delta += f" · 255 hariç {fmt_int(excluded)} px"
            col1.metric(f1_label, fmt_pct_opt(metrics["F1"]), iou_delta,
                        delta_color="off", delta_arrow="off", border=True)
            col2.metric("Precision / Recall",
                        f"{fmt_pct_opt(metrics['Precision'])} / {fmt_pct_opt(metrics['Recall'])}",
                        f"FP {fmt_int(counts['fp'])} · FN {fmt_int(counts['fn'])} px",
                        delta_color="off", delta_arrow="off", border=True)
        col3.metric(
            "En az 16 piksellik değişim bölgeleri",
            fmt_int(regions["count"]),
            f"Toplam tahmin alanı: {fmt_pct(changed_pct)} ({fmt_int(regions['total_pixels'])} px)",
            delta_color="off", delta_arrow="off", border=True,
        )
        col4.metric(
            "Çıkarım Süresi",
            f"{fmt_float(elapsed)} sn",
            f"CPU · float32 · {fmt_int(tile_count)} parça",
            delta_color="off", delta_arrow="off", border=True,
        )
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Görüntü Boyutu",
            f"{fmt_int(width)} x {fmt_int(height)} px",
            f"{fmt_int(tile_count)} parça (256 x 256)",
            delta_color="off", delta_arrow="off", border=True,
        )
        col2.metric(
            "En az 16 piksellik değişim bölgeleri",
            fmt_int(regions["count"]),
            f"Toplam tahmin alanı: {fmt_pct(changed_pct)} ({fmt_int(regions['total_pixels'])} px)",
            delta_color="off", delta_arrow="off", border=True,
        )
        col3.metric(
            "Çıkarım Süresi",
            f"{fmt_float(elapsed)} sn",
            f"CPU · float32 · {fmt_int(tile_count)} parça",
            delta_color="off", delta_arrow="off", border=True,
        )


def show_centered_image(image_bytes, caption):
    _, center, _ = st.columns([0.55, 2.3, 0.55])
    center.image(image_bytes, width="stretch")
    center.caption(caption)


def show_side_by_side_images(before, before_title, right_image, right_title, caption):
    col_left, col_right = st.columns(2)
    col_left.subheader(before_title)
    col_left.image(before, width="stretch")
    col_right.subheader(right_title)
    col_right.image(right_image, width="stretch")
    st.caption(caption)


def render_method_comparison(result, before, after, alpha):
    ensure_siamese_prediction(result, before, after)
    status = result.get("siamese_status")
    if status == "missing":
        st.info(result["siamese_message"])
    elif status == "invalid":
        st.error(result["siamese_message"])

    panels = [("Piksel Farkı", result["baseline_prediction"])]
    if result.get("siamese_prediction") is not None:
        panels.append(("Siamese U-Net", result["siamese_prediction"]))
    panels.append(("TinyCD", result["prediction"]))

    reference = result.get("reference")
    label_mask = result.get("label_mask")
    valid_mask = result.get("valid_mask")
    full_coverage = bool(result.get("full_coverage", True))
    if reference is None:
        st.info(
            "Bu sahnede kullanılabilir referans etiketi yok; F1, Precision/Recall ve hata analizi yerine "
            "tahmin katmanları gösteriliyor."
        )
    elif valid_mask is not None and not valid_mask.any():
        st.info(
            "Bu sahnedeki tüm pikseller değerlendirme dışı (255) işaretlidir; "
            "metrik hesaplanmaz ve sahne 'değişim yok' olarak yorumlanmaz."
        )
    elif not full_coverage:
        st.info(
            "Bu sahnede tam kapsamı doğrulanmamış veya kısmi referans etiketi bulunduğu için "
            "FP, Precision, F1 ve IoU hesaplanmaz; yalnızca etiketli bölgelerde görsel karşılaştırma gösterilir."
        )

    columns = st.columns(len(panels))
    for column, (name, mask) in zip(columns, panels, strict=True):
        if reference is None:
            column.subheader(name)
            column.image(png_bytes(prediction_overlay(after, mask, alpha=alpha)), width="stretch")
            column.caption(
                f"Tahmin alanı: {fmt_pct(float(mask.mean()))} ({fmt_int(int(mask.sum()))} px)"
            )
            continue

        counts, metrics = _score_mask(
            mask, reference, label_mask=label_mask, full_coverage=full_coverage
        )
        if counts.get("all_excluded"):
            heading = f"{name} · Değerlendirilemez"
            caption = f"Geçerli piksel yok (tümü 255: {fmt_int(counts['excluded_pixels'])} px)"
        elif not full_coverage:
            heading = f"{name} · Etiketli Recall {fmt_pct_opt(metrics['Recall'])}"
            caption = (
                f"TP {fmt_int(counts['tp'])} · FN {fmt_int(counts['fn'])} px "
                f"(kısmi/belirsiz kapsam, FP kapalı)"
            )
        elif int(counts.get("change_pixels", 0)) > 0:
            heading = f"{name} · F1 {fmt_pct_opt(metrics['F1'])}"
            caption = (
                f"TP {fmt_int(counts['tp'])} · FP {fmt_int(counts['fp'])} · FN {fmt_int(counts['fn'])} px"
            )
        else:
            heading = f"{name} · Yanlış alarm {fmt_int(counts['fp'])} px"
            caption = (
                f"TP {fmt_int(counts['tp'])} · FP {fmt_int(counts['fp'])} · FN {fmt_int(counts['fn'])} px"
            )
        column.subheader(heading)
        column.image(
            png_bytes(
                error_overlay(
                    after, mask, reference, alpha=alpha,
                    valid_mask=valid_mask, show_fp=full_coverage,
                )
            ),
            width="stretch",
        )
        column.caption(caption)

    if reference is not None:
        has_excluded = valid_mask is not None and bool((~valid_mask).any())
        st.caption(error_legend_caption(show_fp=full_coverage, has_excluded=has_excluded))
    st.caption(COMPARISON_TEST_SUMMARY)


def show_result(result, before, after):
    st.divider()
    reference = result.get("reference")
    label_mask = result.get("label_mask")
    valid_mask = result.get("valid_mask")
    full_coverage = bool(result.get("full_coverage", True))
    is_manual_external_ref = bool(result.get("is_manual_external_ref", False))
    if reference is None:
        view_modes = VIEW_MODES_NO_REF
        view_mode_key = "view_mode_noref"
    elif is_manual_external_ref:
        view_modes = VIEW_MODES_WITH_MANUAL_REF
        view_mode_key = "view_mode_manual_ref"
    else:
        view_modes = VIEW_MODES_WITH_REF
        view_mode_key = "view_mode_ref"
    if view_mode_key in st.session_state and st.session_state[view_mode_key] not in view_modes:
        st.session_state[view_mode_key] = view_modes[0]

    ctrl_mode, ctrl_alpha = st.columns([3.0, 1.4], vertical_alignment="bottom")
    mode = ctrl_mode.segmented_control(
        "Görünüm", view_modes, default=view_modes[0], required=True, key=view_mode_key,
    )
    alpha = ctrl_alpha.slider("Katman opaklığı", 0.20, 0.90, 0.55, 0.05, key="alpha")

    probabilities = result["probabilities"]
    prediction = result["prediction"]
    regions = result["regions"]
    before_title = result.get("before_title", "Önce (T1)")
    after_title = result.get("after_title", "Sonra (T2)")

    if reference is None and result.get("reference_error"):
        st.warning(result["reference_error"])
    elif is_manual_external_ref:
        if not result.get("reference_reviewed", False):
            st.info(
                "Proje içi manuel referans uyarısı (reviewed=false): Bu etiketler ajan + bağımsız QA ile "
                "üretilmiştir, insan onayı tamamlanmamıştır ve resmi LEVIR-CD test skoru değildir."
            )
        if result.get("reference_scope_note_tr"):
            st.caption(f"Referans notu: {result['reference_scope_note_tr']}")

    render_metrics(
        prediction,
        reference,
        regions,
        result["elapsed"],
        label_mask=label_mask,
        full_coverage=full_coverage,
        reference_coverage=result.get("reference_coverage", "full_frame"),
        is_manual_external_ref=is_manual_external_ref,
    )
    scene = result["scene"]

    if mode == "Tahmin Katmanı":
        overlay = png_bytes(prediction_overlay(after, prediction, alpha=alpha))
        overlay_caption = "Mavi katman: TinyCD değişim tahmini (sabit karar eşiği p > 0,5)."
        if reference is None or is_manual_external_ref:
            show_side_by_side_images(
                before,
                before_title,
                overlay,
                f"{after_title} · TinyCD Tahmini",
                overlay_caption,
            )
        else:
            show_centered_image(overlay, overlay_caption)
    elif mode == "Hata Analizi":
        counts, _ = _score_mask(
            prediction, reference, label_mask=label_mask, full_coverage=full_coverage
        )
        has_excluded = valid_mask is not None and bool((~valid_mask).any())
        comp = png_bytes(
            comparison_image(
                after, prediction, reference, scene,
                alpha=alpha, valid_mask=valid_mask, show_fp=full_coverage,
                title=result.get("display_title"),
            )
        )
        excluded = int(counts.get("excluded_pixels", 0))
        if counts.get("all_excluded"):
            err_caption = (
                f"Değerlendirilebilir piksel yok (tümü 255: {fmt_int(excluded)} px); "
                "sahne 'değişim yok' olarak yorumlanmaz."
            )
        elif not full_coverage:
            err_caption = (
                f"Doğru (TP): {fmt_int(counts['tp'])} px · "
                f"Kaçırılan (FN): {fmt_int(counts['fn'])} px · "
                f"Kısmi/belirsiz kapsam (etiketsiz alanlar FP sayılmaz)"
            )
            if excluded:
                err_caption += f" · Değerlendirme dışı (255): {fmt_int(excluded)} px"
        else:
            err_caption = (
                f"Doğru (TP): {fmt_int(counts['tp'])} px · "
                f"Kaçırılan (FN): {fmt_int(counts['fn'])} px · "
                f"Fazladan (FP): {fmt_int(counts['fp'])} px"
            )
            if excluded:
                err_caption += f" · Değerlendirme dışı (255): {fmt_int(excluded)} px"
        show_centered_image(
            comp,
            f"{err_caption} · {error_legend_caption(show_fp=full_coverage, has_excluded=has_excluded)}",
        )
    elif mode == "Referans Maskesi":
        ref_overlay = png_bytes(reference_mask_overlay(after, label_mask, alpha=alpha))
        lost_px = int((label_mask == 1).sum())
        new_px = int((label_mask == 2).sum())
        unc_px = int((label_mask == 255).sum())
        show_side_by_side_images(
            before,
            before_title,
            ref_overlay,
            f"{after_title} · Manuel Referans Maskesi",
            (
                f"Kırmızı: kayıp yapı (1, {fmt_int(lost_px)} px) · "
                f"Turkuaz: yeni yapı (2, {fmt_int(new_px)} px) · "
                f"Sarı: belirsiz / değerlendirme dışı (255, {fmt_int(unc_px)} px). "
                "TinyCD ikili değişim tespiti yapar; yapım/yıkım ayrımı manuel referans etiketinden gelir."
            ),
        )
    elif mode == "Olasılık Haritası":
        heat = png_bytes(probability_heatmap(after, probabilities, threshold=THRESHOLD,
                                             alpha=min(0.95, max(alpha, 0.45))))
        heat_caption = (
            "Koyu mor, turuncu ve parlak sarı artan değişim olasılığını gösterir. "
            "Mavi çizgi sabit karar eşiğini (p > 0,5) işaretler."
        )
        if reference is None or is_manual_external_ref:
            show_side_by_side_images(
                before,
                before_title,
                heat,
                f"{after_title} · Olasılık Haritası",
                heat_caption,
            )
        else:
            show_centered_image(heat, heat_caption)
    else:
        render_method_comparison(result, before, after, alpha)

    if reference is not None:
        _, dl_left, dl_right, _ = st.columns([0.55, 1.15, 1.15, 0.55])
        dl_left.download_button(
            "TinyCD değişim maskesini indir (.png)", result["mask_png"],
            file_name=f"{scene}_mask.png", mime="image/png",
            on_click="ignore", width="stretch",
        )
        dl_right.download_button(
            "TinyCD karşılaştırma görselini indir (.png)",
            png_bytes(
                comparison_image(
                    after, prediction, reference, scene,
                    alpha=alpha, valid_mask=valid_mask, show_fp=full_coverage,
                    title=result.get("display_title"),
                )
            ),
            file_name=f"{scene}_karsilastirma.png", mime="image/png",
            on_click="ignore", width="stretch",
        )
    else:
        _, dl_center, _ = st.columns([0.55, 2.3, 0.55])
        dl_center.download_button(
            "TinyCD değişim maskesini indir (.png)", result["mask_png"],
            file_name=f"{scene}_mask.png", mime="image/png",
            on_click="ignore", width="stretch",
        )


def main():
    st.set_page_config(page_title="Bina Değişimi · TinyCD", layout="wide")
    st.title("Bina Değişimi · TinyCD")
    st.caption(TEST_RESULT)

    custom_scenes = load_custom_scenes()
    custom_by_id = {scene["id"]: scene for scene in custom_scenes}
    splits = available_splits(custom_scenes)
    col_split, col_scene, col_random, col_action = st.columns(
        [2.1, 1.9, 0.9, 1.0], vertical_alignment="bottom"
    )
    split = col_split.segmented_control(
        "Veri bölümü", splits, default=splits[0], required=True,
        format_func=lambda key: SPLIT_LABELS[key],
        key="split", on_change=clear_scene_result,
    )
    if split == "custom":
        cat_counts = {}
        for scene in custom_scenes:
            cat = scene["category_tr"]
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        cat_options = (ALL_CATEGORIES_LABEL,) + tuple(
            cat for cat in s25b.DEMO_CATEGORIES_TR if cat_counts.get(cat, 0) > 0
        )
        selected_category = st.selectbox(
            "Senaryo kategorisi",
            cat_options,
            format_func=lambda c: (
                f"{ALL_CATEGORIES_LABEL} ({len(custom_scenes)})"
                if c == ALL_CATEGORIES_LABEL
                else f"{c} ({cat_counts[c]})"
            ),
            key="custom_category",
            on_change=clear_scene_result,
        )
        filtered = (
            custom_scenes
            if selected_category == ALL_CATEGORIES_LABEL
            else tuple(s for s in custom_scenes if s["category_tr"] == selected_category)
        )
        scenes = tuple(scene["id"] for scene in filtered)
        scene_key = "scene_custom"
        if scene_key in st.session_state and st.session_state[scene_key] not in scenes:
            st.session_state[scene_key] = scenes[0]
        sample = col_scene.selectbox(
            "Yer seç", scenes,
            format_func=lambda sid: format_custom_scene_name(custom_by_id[sid]),
            key=scene_key, on_change=clear_scene_result,
        )
    else:
        scenes = scenes_for_split(split)
        scene_key = f"scene_{split}"
        sample = col_scene.selectbox(
            "Örnek seç", scenes, format_func=format_scene_name,
            key=scene_key, on_change=clear_scene_result,
        )

    col_random.button(
        "Rastgele örnek",
        disabled=(split != "val" or len(scenes) < 2),
        on_click=pick_random_validation_scene,
        args=(scenes, scene_key),
        width="stretch",
    )
    run_clicked = col_action.button("Değişimi göster", type="primary", width="stretch")

    reference_path = None
    reference_expected_sha256 = None
    multiclass_reference = False
    reference_coverage = "full_frame"
    reference_reviewed = True
    reference_scope_note_tr = ""
    display_title = None
    if split == "custom":
        scene_meta = custom_by_id[sample]
        display_title = scene_meta["display_name_tr"]
        resolution = f"{float(scene_meta['target_resolution_m']):g}".replace(".", ",")
        if scene_meta.get("reference_expected"):
            if not scene_meta.get("reference_file_exists"):
                ref_status = "Referans dosyası eksik"
            elif scene_meta.get("reference_reviewed"):
                ref_status = f"Proje piksel referansı ({scene_meta['reference_coverage']})"
            else:
                ref_status = (
                    f"Proje piksel referansı ({scene_meta['reference_coverage']}, reviewed=false)"
                )
        else:
            ref_status = "Referans maskesi yok"
        st.caption(
            f"Yer: {scene_meta['display_name_tr']} · "
            f"Kategori: {scene_meta['category_tr']} · "
            f"Tarihler: {scene_meta['t1_date']} -> {scene_meta['t2_date']} · "
            f"Çözünürlük: {resolution} m/piksel · "
            f"Alan: {fmt_extent(scene_meta['ground_extent_m'])} "
            f"({scene_meta['width']} x {scene_meta['height']} px, {scene_meta['crs']})"
        )
        st.caption(
            f"Açıklama: {scene_meta['short_note_tr']} · {ref_status} · "
            f"Kaynak: {scene_meta['provider']} · "
            f"Lisans: {scene_meta['license']} ({scene_meta['license_url']})"
        )
        t1_path = Path(scene_meta["t1_path"])
        t2_path = Path(scene_meta["t2_path"])
        if not (t1_path.is_file() and t2_path.is_file()):
            st.warning(
                f"{scene_meta['display_name_tr']} için yerel görüntü dosyaları bulunamadı. "
                "Hazırlamak için aşağıdaki komutu çalıştırın:"
            )
            st.code(scene_meta.get("prepare_cmd", PREPARE_CUSTOM_CMD), language="bash")
            return
        try:
            before = load_demo_image(t1_path)
            after = load_demo_image(t2_path)
        except OSError as error:
            st.error(f"Örnek görüntü açılamadı. {error}")
            return
        before_title = f"Önce ({scene_meta['t1_date']})"
        after_title = f"Sonra ({scene_meta['t2_date']})"
        has_reference = bool(scene_meta.get("reference_expected", scene_meta["has_reference"]))
        reference_path = scene_meta["reference_path"]
        reference_expected_sha256 = scene_meta.get("reference_expected_sha256")
        multiclass_reference = has_reference
        reference_coverage = str(scene_meta.get("reference_coverage", "unknown"))
        reference_reviewed = bool(scene_meta.get("reference_reviewed", False))
        reference_scope_note_tr = scene_meta.get("reference_scope_note_tr", "")
    else:
        if sample in SENSITIVITY_OVERLAPS:
            st.caption(
                "Not: Bu test çifti eğitim alanıyla kısmen örtüşür "
                "(126 çiftlik duyarlılık analizinde dışarıda tutulur: F1 %90,45)."
            )
        split_dir = DEFAULT_DATA_ROOT / split
        try:
            before, after = (load_demo_image(split_dir / side / sample) for side in ("A", "B"))
        except OSError as error:
            st.error(f"Örnek görüntü açılamadı. {error}")
            return
        before_title = "Önce (T1)"
        after_title = "Sonra (T2)"
        has_reference = True

    for column, title, image in zip(
        st.columns(2), (before_title, after_title), (before, after), strict=True
    ):
        column.subheader(title)
        column.image(image, width="stretch")

    if run_clicked:
        try:
            with st.spinner("TinyCD değişim haritasını hesaplıyor…"):
                st.session_state["scene_result"] = make_scene_result(
                    split,
                    sample,
                    before,
                    after,
                    has_reference=has_reference,
                    reference_path=reference_path,
                    reference_expected_sha256=reference_expected_sha256,
                    multiclass_reference=multiclass_reference,
                    reference_coverage=reference_coverage,
                    reference_reviewed=reference_reviewed,
                    reference_scope_note_tr=reference_scope_note_tr,
                    display_title=display_title,
                    before_title=before_title,
                    after_title=after_title,
                )
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Tahmin oluşturulamadı. {error}")

    result = st.session_state.get("scene_result")
    if result and result["key"] == f"{split}/{sample}":
        show_result(result, before, after)


if __name__ == "__main__":
    main()
