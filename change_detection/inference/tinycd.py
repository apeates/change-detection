"""Load TinyCD offline and predict a full-resolution change mask on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from change_detection.constants import (
    BATCH_SIZE,
    CHECKPOINT_NAME,
    CHECKPOINT_SHA256,
    DEMO_SCENES,
    EPOCH,
    LEGACY_CHECKPOINT_NAME,
    LEGACY_CHECKPOINT_SHA256,
    MAX_SCENE_SIZE,
    MIN_REGION_PIXELS,
    MIN_SCENE_SIZE,
    MODEL_SOURCE_HASHES,
    PIXEL_BASELINE_THRESHOLD,
    SCENE_SIZE,
    SIAMESE_SHA256,
    TEST_DEMO_SCENES,
    THRESHOLD,
    TILE_SIZE,
    UPSTREAM_COMMIT,
)
from change_detection.data.levir_data import DEFAULT_DATA_ROOT
from change_detection.data.levir_tiles import tile_regions
from change_detection.evaluation.metrics import (
    ReferenceSpec,
    change_counts,
    change_counts_with_ignore,
    classify_reference_scoring_state,
    count_regions,
    metrics_from_counts,
    metrics_from_counts_with_ignore,
    predict_change,
    score_prediction,
    summarize_prediction_mask,
)
from change_detection.inference.siamese import (
    load_siamese_model as _load_siamese_model,
    pad_for_tiling,
    padded_dimensions,
    predict_siamese_scene,
    tile_count_for_shape,
    validate_image_pair,
    verify_sha256,
)
from change_detection.paths import (
    SIAMESE_CHECKPOINT_PATH,
    TINYCD_ARTIFACTS_ROOT,
    TINYCD_RESULTS_ROOT,
)


ARTIFACTS = TINYCD_ARTIFACTS_ROOT
SIAMESE_CHECKPOINT = SIAMESE_CHECKPOINT_PATH
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def install_checkpoint(source):
    target = ARTIFACTS / CHECKPOINT_NAME
    if source.resolve() == target.resolve():
        return target
    with source.open("rb") as incoming:
        verify_sha256(incoming, source, CHECKPOINT_SHA256)
        incoming.seek(0)
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=ARTIFACTS, delete=False) as outgoing:
            pending = Path(outgoing.name)
            try:
                shutil.copyfileobj(incoming, outgoing)
                outgoing.flush()
                with pending.open("rb") as copied:
                    verify_sha256(copied, pending, CHECKPOINT_SHA256)
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
    return target


def model_class():
    root = ARTIFACTS / f"tinycd-{UPSTREAM_COMMIT}"
    for name, expected in MODEL_SOURCE_HASHES.items():
        path = root / name
        with path.open("rb") as stream:
            verify_sha256(stream, path, expected)
        module = name.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        if (
            module in sys.modules
            and Path(getattr(sys.modules[module], "__file__", "") or "").resolve() != path.resolve()
        ):
            raise RuntimeError(f"{module} is already imported from another location.")
    sys.path.insert(0, str(root))
    try:
        from models.change_classifier import ChangeClassifier

        return ChangeClassifier
    finally:
        sys.path.remove(str(root))


def load_verified_model(checkpoint, expected_sha256, expected_epoch=EPOCH):
    """Verify SHA-256, pinned model sources, epoch, and strict TinyCD weights on CPU."""
    path = Path(checkpoint)
    with path.open("rb") as stream:
        digest = verify_sha256(stream, path, expected_sha256)
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    if saved.get("epoch") != expected_epoch:
        raise ValueError(f"{path}: expected epoch {expected_epoch}, got {saved.get('epoch')}.")
    model = model_class()(bkbn_name="efficientnet_b4", pretrained=False,
                          output_layer_bkbn="3", freeze_backbone=False)
    model.load_state_dict(saved["model"], strict=True)
    model = model.to(device="cpu", dtype=torch.float32).eval()
    return model, {"epoch": expected_epoch, "sha256": digest, "path": str(path)}


def load_model(checkpoint=None):
    path = Path(checkpoint) if checkpoint is not None else ARTIFACTS / CHECKPOINT_NAME
    return load_verified_model(path, CHECKPOINT_SHA256, expected_epoch=EPOCH)


def load_siamese_model(checkpoint=None):
    """Verify SHA-256 and load the frozen local Siamese U-Net checkpoint on CPU."""
    return _load_siamese_model(SIAMESE_CHECKPOINT if checkpoint is None else checkpoint)


def normalized_batch(image, regions):
    batch = np.stack([image[region].transpose(2, 0, 1) for region in regions]).astype(np.float32)
    batch /= np.float32(255)
    return torch.from_numpy(np.ascontiguousarray((batch - MEAN) / STD))


@torch.inference_mode()
def predict_probabilities(model, before, after):
    """Predict from two aligned RGB arrays. Return an (H, W) float32 probability map."""
    height, width = validate_image_pair(before, after)
    padded_before = pad_for_tiling(before)
    padded_after = pad_for_tiling(after)
    padded_h, padded_w = padded_before.shape[:2]
    model.eval()
    regions = [region for _, _, region in tile_regions(padded_h, padded_w)]
    probabilities_map = np.empty((padded_h, padded_w), dtype=np.float32)
    for start in range(0, len(regions), BATCH_SIZE):
        batch = regions[start:start + BATCH_SIZE]
        probabilities = model(normalized_batch(padded_before, batch), normalized_batch(padded_after, batch))
        if (probabilities.shape != (len(batch), 1, TILE_SIZE, TILE_SIZE)
                or not torch.isfinite(probabilities).all()):
            raise RuntimeError("TinyCD returned invalid probabilities.")
        for region, tile in zip(batch, probabilities[:, 0].numpy(), strict=True):
            probabilities_map[region] = tile
    if padded_h == height and padded_w == width:
        return probabilities_map
    return np.ascontiguousarray(probabilities_map[:height, :width])


@torch.inference_mode()
def predict_scene(model, before, after, threshold=THRESHOLD):
    """Predict from two aligned RGB arrays. Return an (H, W) boolean mask."""
    return predict_probabilities(model, before, after) > threshold


def load_demo_image(path, mode="RGB"):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def load_multiclass_reference(
    path,
    expected_shape=None,
    expected_sha256=None,
    *,
    require_sha256=False,
):
    """Load and verify a single-channel 8-bit manual reference mask with codes {0, 1, 2, 255}."""
    ref_path = Path(path)
    normalized_sha = None if expected_sha256 is None else str(expected_sha256).strip().lower()
    if require_sha256 and not normalized_sha:
        raise ValueError("reference_hash_missing: Güvenilir referans SHA-256 özeti eksik.")
    if normalized_sha is not None:
        if len(normalized_sha) != 64 or any(ch not in "0123456789abcdef" for ch in normalized_sha):
            raise ValueError("reference_hash_missing: Beklenen referans SHA-256 biçimi geçersiz.")
        with ref_path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != normalized_sha:
            raise ValueError("reference_hash_mismatch: Referans maskesinin SHA-256 özeti eşleşmiyor.")
    with Image.open(ref_path) as image:
        if image.mode != "L":
            raise ValueError(
                f"reference_invalid_mask: expected 8-bit grayscale ('L') mask, got {image.mode!r}."
            )
        mask = np.asarray(image, dtype=np.uint8)
    if expected_shape is not None and mask.shape != tuple(expected_shape):
        raise ValueError(
            f"reference_invalid_mask: reference mask dimensions {mask.shape} do not match image {tuple(expected_shape)}."
        )
    valid_codes = (0, 1, 2, 255)
    if not np.isin(mask, valid_codes).all():
        unexpected = sorted(int(v) for v in np.unique(mask) if int(v) not in valid_codes)
        raise ValueError(f"reference_invalid_mask: unexpected reference mask codes {unexpected}.")
    return mask


def build_scene_result(
    model,
    split,
    sample,
    before,
    after,
    *,
    reference_spec: ReferenceSpec | None = None,
    has_reference=True,
    reference_path=None,
    reference_expected_sha256=None,
    multiclass_reference=False,
    reference_coverage=None,
    reference_reviewed=None,
    reference_status=None,
    reference_warning_tr=None,
    reference_scope_note_tr="",
    display_title=None,
    before_title="Önce (T1)",
    after_title="Sonra (T2)",
    data_root=None,
    min_region_pixels=MIN_REGION_PIXELS,
    baseline_threshold=PIXEL_BASELINE_THRESHOLD,
    include_mask_png: bool = True,
):
    """Run TinyCD + pixel-diff baseline and verify any attached reference mask without UI dependencies."""
    if reference_spec is not None:
        has_reference = reference_spec.has_reference
        reference_path = reference_spec.path
        reference_expected_sha256 = reference_spec.expected_sha256
        multiclass_reference = reference_spec.multiclass
        reference_coverage = reference_spec.coverage
        reference_reviewed = reference_spec.reviewed
        reference_status = reference_spec.status
        reference_warning_tr = reference_spec.warning_tr
        reference_scope_note_tr = reference_spec.scope_note_tr

    started = perf_counter()
    probabilities = predict_probabilities(model, before, after)
    elapsed = perf_counter() - started
    prediction = probabilities > THRESHOLD
    scene = Path(sample).stem
    if reference_coverage is None:
        resolved_coverage = "unknown" if multiclass_reference else ("full_frame" if has_reference else "none")
    else:
        resolved_coverage = str(reference_coverage)
    if reference_reviewed is None:
        resolved_reviewed = (not multiclass_reference) and bool(has_reference)
    else:
        resolved_reviewed = bool(reference_reviewed)
    full_coverage = (not multiclass_reference) or (resolved_coverage == "full_frame")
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
        "regions": count_regions(prediction, min_pixels=min_region_pixels),
        "elapsed": elapsed,
        "baseline_prediction": predict_change(before, after, baseline_threshold),
        "label_mask": None,
        "valid_mask": None,
        "reference": None,
        "reference_coverage": resolved_coverage if has_reference else "none",
        "full_coverage": bool(full_coverage),
        "reference_reviewed": resolved_reviewed,
        "is_manual_external_ref": bool(multiclass_reference),
        "reference_status": "none",
        "reference_warning_tr": reference_warning_tr,
        "reference_scope_note_tr": reference_scope_note_tr,
    }
    if include_mask_png:
        from change_detection.visualization.tinycd_demo_images import mask_png

        result["mask_png"] = mask_png(prediction)

    if has_reference:
        preblocked_statuses = {
            "reference_package_missing",
            "reference_package_invalid",
            "reference_package_mismatch",
            "reference_hash_missing",
            "reference_metadata_conflict",
            "reference_file_missing",
        }
        if reference_status in preblocked_statuses:
            result["reference_status"] = str(reference_status)
            result["reference_error"] = (
                f"Referans maskesi doğrulanamadı ({reference_status}): "
                f"{reference_warning_tr or 'Güvenilir referans kaydı eksik veya çelişkili.'} "
                "Karşılaştırma ve metrikler durduruldu; yalnızca tahmin gösteriliyor."
            )
            return result
        root = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
        resolved_ref = Path(reference_path) if reference_path is not None else (root / split / "label" / sample)
        try:
            if multiclass_reference:
                label_mask = load_multiclass_reference(
                    resolved_ref,
                    expected_shape=before.shape[:2],
                    expected_sha256=reference_expected_sha256,
                    require_sha256=True,
                )
                result["label_mask"] = label_mask
                result["reference"] = (label_mask == 1) | (label_mask == 2)
                result["valid_mask"] = label_mask != 255
                result["reference_status"] = (
                    "verified_all_excluded" if not result["valid_mask"].any() else "verified"
                )
            else:
                ref = load_demo_image(resolved_ref, "L") >= 128
                if ref.shape != before.shape[:2]:
                    raise ValueError(
                        f"reference_invalid_mask: Referans boyutu {ref.shape} görüntü boyutu {before.shape[:2]} ile uyuşmuyor."
                    )
                result["reference"] = ref
                result["valid_mask"] = None
                result["reference_status"] = "verified"
        except FileNotFoundError:
            result["reference"] = None
            result["label_mask"] = None
            result["valid_mask"] = None
            result["reference_status"] = "reference_file_missing"
            result["reference_error"] = (
                "Referans maskesi doğrulanamadı (reference_file_missing): Dosya bulunamadı. "
                "Karşılaştırma ve metrikler durduruldu; yalnızca tahmin gösteriliyor."
            )
        except (OSError, ValueError) as error:
            msg = str(error)
            status_code = "reference_invalid_mask"
            for code in (
                "reference_hash_missing",
                "reference_hash_mismatch",
                "reference_invalid_mask",
            ):
                if msg.startswith(f"{code}:"):
                    status_code = code
                    msg = msg.split(":", 1)[1].strip()
                    break
            result["reference"] = None
            result["label_mask"] = None
            result["valid_mask"] = None
            result["reference_status"] = status_code
            result["reference_error"] = (
                f"Referans maskesi doğrulanamadı ({status_code}): {msg} "
                "Karşılaştırma ve metrikler durduruldu; yalnızca tahmin gösteriliyor."
            )
    return result


def compute_method_comparison(
    result,
    before,
    after,
    *,
    siamese_loader=None,
    siamese_checkpoint=None,
    min_region_pixels=MIN_REGION_PIXELS,
):
    """Attach lazy Siamese U-Net prediction and score all three methods without re-running TinyCD."""
    if "siamese_status" not in result:
        checkpoint = Path(siamese_checkpoint) if siamese_checkpoint is not None else Path(SIAMESE_CHECKPOINT)
        try:
            if siamese_loader is not None:
                model = siamese_loader(checkpoint)
            else:
                model, _ = load_siamese_model(checkpoint)
            started = perf_counter()
            siam_pred = predict_siamese_scene(model, before, after)
            result["siamese_elapsed"] = perf_counter() - started
            result["siamese_prediction"] = siam_pred
            result["siamese_status"] = "ready"
            result["siamese_message"] = None
            result["siamese_public_message"] = None
        except FileNotFoundError:
            result["siamese_prediction"] = None
            result["siamese_status"] = "missing"
            result["siamese_message"] = (
                f"Siamese U-Net ağırlığı bulunamadı. Beklenen yerel dosya yolu: {checkpoint}"
            )
            result["siamese_public_message"] = (
                "Siamese U-Net ağırlığı yerelde bulunamadı; Piksel Farkı ve TinyCD sonuçları gösteriliyor."
            )
        except (OSError, ValueError, RuntimeError) as error:
            result["siamese_prediction"] = None
            result["siamese_status"] = "invalid"
            result["siamese_message"] = f"Siamese U-Net ağırlığı doğrulanamadı: {error}"
            result["siamese_public_message"] = (
                "Siamese U-Net ağırlığı doğrulanamadı; Piksel Farkı ve TinyCD sonuçları gösteriliyor."
            )

    reference = result.get("reference")
    label_mask = result.get("label_mask")
    full_coverage = bool(result.get("full_coverage", True))
    methods = []
    specs = (
        ("pixel_diff", "Piksel Farkı", "mean_abs_rgb > 30", result["baseline_prediction"], "ready", None, None),
        (
            "siamese_unet",
            "Siamese U-Net",
            "logit > 0",
            result.get("siamese_prediction"),
            result.get("siamese_status", "missing"),
            result.get("siamese_public_message"),
            None,
        ),
        (
            "tinycd",
            "TinyCD",
            "p > 0.5",
            result["prediction"],
            "ready",
            None,
            result.get("regions") if min_region_pixels == MIN_REGION_PIXELS else None,
        ),
    )
    for method_id, display_name, decision_rule, mask, status, reason, cached_regions in specs:
        entry = {
            "id": method_id,
            "name": display_name,
            "decision_rule": decision_rule,
            "status": status,
            "unavailable_reason": reason,
            "summary": None,
            "scoring_state": None,
            "counts": None,
            "metrics": None,
        }
        if mask is not None and status == "ready":
            entry["summary"] = summarize_prediction_mask(
                mask, min_region_pixels=min_region_pixels, regions=cached_regions
            )
            if reference is not None:
                counts, metrics = score_prediction(
                    mask, reference, label_mask=label_mask, full_coverage=full_coverage
                )
                entry["counts"] = counts
                entry["metrics"] = metrics
                entry["scoring_state"] = classify_reference_scoring_state(counts)
        methods.append(entry)
    return methods


def _require_mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"Archived benchmark field {label!r} must be a JSON object.")
    return value


def _require_int_field(mapping, key, label):
    if key not in mapping:
        raise KeyError(f"Missing archived benchmark field {label}.{key}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Archived benchmark field {label}.{key} must be numeric.")
    return int(val)


def _require_str_field(mapping, key, label):
    if key not in mapping:
        raise KeyError(f"Missing archived benchmark field {label}.{key}")
    val = mapping[key]
    if not isinstance(val, str) or not val:
        raise ValueError(f"Archived benchmark field {label}.{key} must be a non-empty string.")
    return val


def _validate_metrics_dict(value, label, *, required_keys=("F1",)):
    mapping = _require_mapping(value, label)
    validated = {}
    for key, raw in mapping.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Archived benchmark metric {label}.{key} must be numeric.")
        num = float(raw)
        if not np.isfinite(num):
            raise ValueError(f"Archived benchmark metric {label}.{key} must be finite.")
        validated[key] = num
    for req in required_keys:
        if req not in validated:
            raise KeyError(f"Missing archived benchmark metric {label}.{req}")
    return validated


def _validate_counts_dict(value, label):
    mapping = _require_mapping(value, label)
    validated = {}
    for key, raw in mapping.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Archived benchmark count {label}.{key} must be numeric.")
        validated[key] = int(raw)
    return validated


def load_archived_benchmark(results_root=None):
    """Read official LEVIR-CD test benchmark metadata without accessing LEVIR test imagery.

    Active (TinyCD Temporal Swap) and legacy (TinyCD Standard) official/sensitivity metrics
    are read dynamically from ``results/tinycd/temporal_swap/summary.json`` and
    ``results/tinycd/summary.json``. Classical Pixel Diff (threshold 30) and Siamese U-Net
    128-pair test metrics are historical published constants recorded in code because no
    standalone machine-readable test JSON is tracked under ``results/`` for those two runs.
    """
    root = Path(results_root) if results_root is not None else TINYCD_RESULTS_ROOT
    swap_summary = _require_mapping(
        json.loads((root / "temporal_swap" / "summary.json").read_text(encoding="utf-8")),
        "temporal_swap.summary",
    )
    legacy_summary = _require_mapping(
        json.loads((root / "summary.json").read_text(encoding="utf-8")),
        "legacy.summary",
    )
    swap_ckpt = _require_mapping(swap_summary["checkpoint"], "temporal_swap.checkpoint")
    leg_ckpt = _require_mapping(legacy_summary["checkpoint"], "legacy.checkpoint")
    swap_off = _require_mapping(swap_summary["official"], "temporal_swap.official")
    swap_sens = _require_mapping(swap_summary["sensitivity"], "temporal_swap.sensitivity")
    leg_off = _require_mapping(legacy_summary["official"], "legacy.official")
    leg_sens = _require_mapping(legacy_summary["sensitivity"], "legacy.sensitivity")
    swap_protocol = _require_mapping(swap_summary["protocol"], "temporal_swap.protocol")

    swap_off_metrics = _validate_metrics_dict(
        swap_off["metrics"],
        "temporal_swap.official.metrics",
        required_keys=("F1", "IoU", "Precision", "Recall"),
    )
    swap_sens_metrics = _validate_metrics_dict(
        swap_sens["metrics"], "temporal_swap.sensitivity.metrics", required_keys=("F1",)
    )
    leg_off_metrics = _validate_metrics_dict(
        leg_off["metrics"], "legacy.official.metrics", required_keys=("F1",)
    )
    leg_sens_metrics = _validate_metrics_dict(
        leg_sens["metrics"], "legacy.sensitivity.metrics", required_keys=("F1",)
    )
    swap_off_counts = _validate_counts_dict(swap_off["counts"], "temporal_swap.official.counts")
    swap_sens_counts = _validate_counts_dict(swap_sens["counts"], "temporal_swap.sensitivity.counts")
    leg_off_counts = _validate_counts_dict(leg_off["counts"], "legacy.official.counts")
    leg_sens_counts = _validate_counts_dict(leg_sens["counts"], "legacy.sensitivity.counts")
    excluded_raw = swap_sens.get("excluded", [])
    if not isinstance(excluded_raw, list):
        raise ValueError("Archived benchmark field 'temporal_swap.sensitivity.excluded' must be a list.")

    swap_pairs = _require_int_field(swap_off, "pairs", "temporal_swap.official")
    swap_patches = _require_int_field(swap_off, "patches", "temporal_swap.official")
    swap_sens_pairs = _require_int_field(swap_sens, "pairs", "temporal_swap.sensitivity")
    leg_pairs = _require_int_field(leg_off, "pairs", "legacy.official")
    leg_sens_pairs = _require_int_field(leg_sens, "pairs", "legacy.sensitivity")

    return {
        "dataset": "LEVIR-CD",
        "split": "test",
        "official_pairs": swap_pairs,
        "official_patches": swap_patches,
        "sensitivity_pairs": swap_sens_pairs,
        "sensitivity_excluded": list(excluded_raw),
        "protocol": dict(swap_protocol),
        "active_model": {
            "role": "default_temporal_swap",
            "name": "TinyCD (Temporal Swap, epoch 40)",
            "checkpoint_file": _require_str_field(swap_ckpt, "file", "temporal_swap.checkpoint"),
            "checkpoint_sha256": _require_str_field(swap_ckpt, "sha256", "temporal_swap.checkpoint"),
            "epoch": _require_int_field(swap_ckpt, "epoch", "temporal_swap.checkpoint"),
            "official": {
                "pairs": swap_pairs,
                "counts": swap_off_counts,
                "metrics": swap_off_metrics,
            },
            "sensitivity": {
                "pairs": swap_sens_pairs,
                "counts": swap_sens_counts,
                "metrics": swap_sens_metrics,
            },
            "source_archive": "results/tinycd/temporal_swap/summary.json",
        },
        "legacy_model": {
            "role": "legacy_standard_audit_only",
            "name": "TinyCD (Standart eğitim, epoch 40)",
            "checkpoint_file": _require_str_field(leg_ckpt, "file", "legacy.checkpoint"),
            "checkpoint_sha256": _require_str_field(leg_ckpt, "sha256", "legacy.checkpoint"),
            "epoch": _require_int_field(leg_ckpt, "epoch", "legacy.checkpoint"),
            "official": {
                "pairs": leg_pairs,
                "counts": leg_off_counts,
                "metrics": leg_off_metrics,
            },
            "sensitivity": {
                "pairs": leg_sens_pairs,
                "counts": leg_sens_counts,
                "metrics": leg_sens_metrics,
            },
            "source_archive": "results/tinycd/summary.json",
        },
        "methods": [
            # Historical 128-pair LEVIR-CD test constants (code-defined; no tracked test JSON).
            {
                "id": "pixel_diff",
                "name": "Piksel Farkı (eşik 30)",
                "role": "classical_baseline",
                "pairs": 128,
                "metrics": {"F1": 0.1022},
            },
            {
                "id": "siamese_unet",
                "name": "Siamese U-Net (30 epoch, logit > 0)",
                "role": "lightweight_cnn",
                "pairs": 128,
                "metrics": {
                    "Precision": 0.7984,
                    "Recall": 0.7556,
                    "F1": 0.7764,
                    "IoU": 0.6345,
                },
            },
            # Dynamically read from tracked results/tinycd/ archives.
            {
                "id": "tinycd_temporal_swap",
                "name": "TinyCD Temporal Swap (40 epoch, p > 0,5)",
                "role": "active_default",
                "pairs": swap_pairs,
                "metrics": dict(swap_off_metrics),
            },
            {
                "id": "tinycd_legacy_standard",
                "name": "TinyCD Standart (40 epoch, p > 0,5, tarihsel)",
                "role": "legacy_reference",
                "pairs": leg_pairs,
                "metrics": dict(leg_off_metrics),
            },
        ],
    }


def _fmt_pct_tr(value: float) -> str:
    return f"%{float(value) * 100:.2f}".replace(".", ",")


def format_official_benchmark_note_tr(results_root=None, *, benchmark=None) -> str:
    """Format the Turkish 128-pair official test F1 summary.

    Combines the archived TinyCD Temporal Swap JSON metric with the code-defined
    historical Pixel Diff and Siamese U-Net 128-pair LEVIR-CD test values.
    """
    data = benchmark if benchmark is not None else load_archived_benchmark(results_root)
    by_id = {entry["id"]: entry for entry in data["methods"]}
    pairs = int(data["official_pairs"])
    px_f1 = _fmt_pct_tr(by_id["pixel_diff"]["metrics"]["F1"])
    siam_f1 = _fmt_pct_tr(by_id["siamese_unet"]["metrics"]["F1"])
    tiny_f1 = _fmt_pct_tr(by_id["tinycd_temporal_swap"]["metrics"]["F1"])
    return (
        f"LEVIR-CD resmi test F1'i ({pairs} çift): Piksel Farkı {px_f1}, "
        f"Siamese U-Net {siam_f1}, TinyCD (Temporal Swap) {tiny_f1}."
    )


def check_validation_scenes(model, metadata, load_seconds):
    split = DEFAULT_DATA_ROOT / "val"
    output = ARTIFACTS / "stage2"
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for sample in DEMO_SCENES:
        before = load_demo_image(split / "A" / sample)
        after = load_demo_image(split / "B" / sample)
        started = perf_counter()
        prediction = predict_scene(model, before, after)
        elapsed = perf_counter() - started
        reference = load_demo_image(split / "label" / sample, "L") >= 128
        if reference.shape != prediction.shape:
            raise ValueError(f"{sample}: reference mask dimensions do not match.")
        counts = change_counts(prediction, reference)
        mask_path = output / f"{Path(sample).stem}_mask.png"
        Image.fromarray(prediction.astype(np.uint8) * 255).save(mask_path)
        rows[sample] = {
            **counts, **metrics_from_counts(**counts), "prediction_seconds": elapsed,
            "mask": str(mask_path),
        }
        print(f"{sample} · {elapsed:.3f} s · {counts}", flush=True)
    (output / "summary.json").write_text(json.dumps({
        "model": metadata, "split": split.name, "threshold": THRESHOLD, "decision": "p > 0.5",
        "tile_size": TILE_SIZE, "batch_size": BATCH_SIZE, "device": "cpu", "dtype": "float32",
        "torch_threads": torch.get_num_threads(), "model_load_seconds": load_seconds, "scenes": rows,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-checkpoint", type=Path, metavar="PATH",
                        help="Verify a downloaded checkpoint and copy it into artifacts/tinycd.")
    parser.add_argument("--validate-scenes", action="store_true",
                        help="Predict and score the two fixed validation demo scenes.")
    args = parser.parse_args()
    try:
        if args.install_checkpoint is not None:
            install_checkpoint(args.install_checkpoint)
        started = perf_counter()
        model, metadata = load_model()
        load_seconds = perf_counter() - started
        if args.validate_scenes:
            check_validation_scenes(model, metadata, load_seconds)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Python {platform.python_version()} · PyTorch {torch.__version__}")
    print(f"TinyCD epoch {metadata['epoch']} · CPU float32 · {load_seconds:.3f} s")
    print(f"Checkpoint SHA-256 {metadata['sha256']}")
    print(metadata["path"])


if __name__ == "__main__":
    main()
