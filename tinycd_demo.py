"""Load TinyCD offline and predict a full-resolution change mask on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
import numpy as np
from PIL import Image

from levir_data import DEFAULT_DATA_ROOT
from levir_tiles import TILE_SIZE, tile_regions


ARTIFACTS = Path(__file__).resolve().parent / "artifacts" / "tinycd"
SIAMESE_CHECKPOINT = Path(__file__).resolve().parent / "runs" / "reference_inputs" / "siamese_best.pt"
SIAMESE_SHA256 = "9ea5ebb4ac896b708576f5e6fa169d29ac846f5b0420b421995e1a64ef1df5f9"
CHECKPOINT_NAME = "epoch_40-485be246.pt"
CHECKPOINT_SHA256 = "d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b"
LEGACY_CHECKPOINT_NAME = "epoch_40-cae2a604.pt"
LEGACY_CHECKPOINT_SHA256 = "dc5eca2b1ed9fa0a37fdf23993f111b9c6b06e71bb33bbcd1e6d5f3bdf64ba2a"
EPOCH = 40
SCENE_SIZE = 1024
MIN_SCENE_SIZE = 64
MAX_SCENE_SIZE = 2048
BATCH_SIZE = 8
THRESHOLD = 0.5
PIXEL_BASELINE_THRESHOLD = 30
MIN_REGION_PIXELS = 16
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
DEMO_SCENES = ("val_56.png", "val_39.png")
TEST_DEMO_SCENES = ("test_102.png", "test_18.png", "test_108.png")
UPSTREAM_COMMIT = "1696827ffb7473c448591aaaa4434d4d4934a1ba"
MODEL_SOURCE_HASHES = {
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/change_classifier.py": "b9ec63a09859afe48617f4ffcb2a71990b4627bad082e39cc71e24e5ba291eab",
    "models/layers.py": "5fcfef498f68b53e069722d3d98dc6019f44fca2f59dc926d4aeabed9802c7fc",
}


def verify_sha256(stream, path, expected):
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual} (expected {expected})")
    return actual


def install_checkpoint(source):
    target = ARTIFACTS / CHECKPOINT_NAME
    if source.resolve() == target:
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
        if module in sys.modules and Path(getattr(sys.modules[module], "__file__", "") or "").resolve() != path:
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


def normalized_batch(image, regions):
    batch = np.stack([image[region].transpose(2, 0, 1) for region in regions]).astype(np.float32)
    batch /= np.float32(255)
    return torch.from_numpy(np.ascontiguousarray((batch - MEAN) / STD))


def validate_image_pair(before, after):
    """Validate two aligned uint8 RGB images within supported scene bounds."""
    for name, image in (("before", before), ("after", after)):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected {name} image to be a uint8 RGB array with shape (H, W, 3).")
        if image.dtype != np.uint8:
            raise ValueError(f"Expected {name} image to have uint8 dtype, got {image.dtype}.")
    if before.shape != after.shape:
        raise ValueError(
            f"Expected two aligned RGB images with matching shapes, got {before.shape} and {after.shape}."
        )
    height, width = before.shape[:2]
    if not (MIN_SCENE_SIZE <= height <= MAX_SCENE_SIZE and MIN_SCENE_SIZE <= width <= MAX_SCENE_SIZE):
        raise ValueError(
            f"Image dimensions ({height}x{width}) must be within "
            f"[{MIN_SCENE_SIZE}, {MAX_SCENE_SIZE}] pixels."
        )
    return height, width


def padded_dimensions(height, width, tile_size=TILE_SIZE):
    """Return (padded_height, padded_width) rounded up to multiples of tile_size."""
    if tile_size <= 0:
        raise ValueError("Tile size must be positive.")
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions ({height}x{width}) must be positive.")
    pad_h = (-height) % tile_size
    pad_w = (-width) % tile_size
    return int(height + pad_h), int(width + pad_w)


def tile_count_for_shape(height, width, tile_size=TILE_SIZE):
    """Return the number of non-overlapping tiles required to cover (height, width)."""
    padded_h, padded_w = padded_dimensions(height, width, tile_size=tile_size)
    return (padded_h // tile_size) * (padded_w // tile_size)


def pad_for_tiling(image, tile_size=TILE_SIZE):
    """Reflect-pad an (H, W, C) array on right and bottom to multiples of tile_size."""
    height, width = image.shape[:2]
    padded_h, padded_w = padded_dimensions(height, width, tile_size=tile_size)
    pad_h = padded_h - height
    pad_w = padded_w - width
    if pad_h == 0 and pad_w == 0:
        return image
    return np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")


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


def load_siamese_model(checkpoint=None):
    """Verify SHA-256 and load the frozen local Siamese U-Net checkpoint on CPU."""
    from train_unet import load_model as load_unet_model

    path = Path(checkpoint) if checkpoint is not None else SIAMESE_CHECKPOINT
    with path.open("rb") as stream:
        digest = verify_sha256(stream, path, SIAMESE_SHA256)
    model = load_unet_model(path, device="cpu")
    if getattr(model, "architecture", None) != "siamese_unet":
        raise ValueError(f"{path}: expected siamese_unet architecture.")
    model = model.to(device="cpu", dtype=torch.float32).eval()
    return model, {"architecture": model.architecture, "sha256": digest, "path": str(path)}


@torch.inference_mode()
def predict_siamese_scene(model, before, after):
    """Predict an (H, W) boolean mask with Siamese U-Net using logit > 0."""
    from evaluate_unet import predict_logits

    height, width = validate_image_pair(before, after)
    padded_before = pad_for_tiling(before)
    padded_after = pad_for_tiling(after)
    padded_shape = padded_before.shape[:2]
    model.eval()
    dummy_mask = np.zeros(padded_shape, dtype=bool)
    logits = predict_logits(model, padded_before, padded_after, dummy_mask, BATCH_SIZE, "cpu")
    if logits.shape != padded_shape or not np.isfinite(logits).all():
        raise RuntimeError("Siamese U-Net returned invalid logits.")
    cropped_logits = logits if padded_shape == (height, width) else np.ascontiguousarray(logits[:height, :width])
    return cropped_logits > 0


def count_regions(mask, min_pixels=16):
    """Count 8-connected foreground regions using fast row run-length union-find."""
    if mask.ndim != 2:
        raise ValueError("Expected a 2D boolean mask.")
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return {"count": 0, "total_pixels": 0, "filtered_pixels": 0}

    parent = []
    sizes = []

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        if sizes[ra] < sizes[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        sizes[ra] += sizes[rb]
        return ra

    padded = np.pad(mask, ((0, 0), (1, 1)), constant_values=False)
    diff = np.diff(padded.astype(np.int8), axis=1)
    prev_runs = []
    for row_index in range(mask.shape[0]):
        starts = np.flatnonzero(diff[row_index] == 1)
        if not len(starts):
            prev_runs = []
            continue
        ends = np.flatnonzero(diff[row_index] == -1)
        curr_runs = []
        prev_idx = 0
        prev_len = len(prev_runs)
        for start, end in zip(starts.tolist(), ends.tolist()):
            node = len(parent)
            parent.append(node)
            sizes.append(end - start)
            while prev_idx < prev_len and prev_runs[prev_idx][1] < start:
                prev_idx += 1
            scan = prev_idx
            while scan < prev_len and prev_runs[scan][0] <= end:
                node = union(node, prev_runs[scan][2])
                scan += 1
            curr_runs.append((start, end, node))
        prev_runs = curr_runs

    roots = {find(index) for index in range(len(parent))}
    kept = [sizes[root] for root in roots if sizes[root] >= min_pixels]
    return {
        "count": len(kept),
        "total_pixels": int(mask.sum()),
        "filtered_pixels": int(sum(kept)),
    }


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


def change_counts_with_ignore(prediction, label_mask, *, full_coverage=True):
    """Score binary change prediction against a {0, 1, 2, 255} manual reference mask.

    - Classes 1 (lost building) and 2 (new building) are unioned into binary change.
    - Class 255 pixels are strictly excluded from TP, FP, FN and all metrics.
    - When ``full_coverage`` is False (partial or unknown coverage) or when every pixel
      is 255 (``valid_pixels == 0``), ``fp`` is reported as ``None`` to prevent misleading
      precision/F1/IoU or false 'no change' reporting.
    """
    pred = np.asarray(prediction, dtype=bool)
    labels = np.asarray(label_mask, dtype=np.uint8)
    if pred.shape != labels.shape or pred.ndim != 2:
        raise ValueError(f"Prediction {pred.shape} and label mask {labels.shape} must match as 2D arrays.")
    valid = labels != 255
    valid_pixels = int(valid.sum())
    lost = (labels == 1) & valid
    added = (labels == 2) & valid
    change = lost | added
    eval_pred = pred & valid
    tp = int((eval_pred & change).sum())
    fn = int((~eval_pred & change).sum())
    fp = int((eval_pred & (labels == 0)).sum()) if (full_coverage and valid_pixels > 0) else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "lost_hits": int((eval_pred & lost).sum()),
        "lost_pixels": int(lost.sum()),
        "new_hits": int((eval_pred & added).sum()),
        "new_pixels": int(added.sum()),
        "change_pixels": int(change.sum()),
        "valid_pixels": valid_pixels,
        "excluded_pixels": int((~valid).sum()),
        "all_excluded": valid_pixels == 0,
        "full_coverage": bool(full_coverage),
    }


def metrics_from_counts_with_ignore(counts):
    """Compute binary change metrics from ``change_counts_with_ignore`` without turning undefined ratios into 0."""
    def _ratio(num, den):
        return (num / den) if (num is not None and den) else None

    if counts.get("all_excluded") or counts.get("valid_pixels", 1) == 0:
        return {
            "Precision": None,
            "Recall": None,
            "F1": None,
            "IoU": None,
            "lost_recall": None,
            "new_recall": None,
        }

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    full = bool(counts.get("full_coverage", fp is not None)) and (fp is not None)
    return {
        "Precision": _ratio(tp, tp + fp) if full else None,
        "Recall": _ratio(tp, tp + fn),
        "F1": _ratio(2 * tp, 2 * tp + fp + fn) if full else None,
        "IoU": _ratio(tp, tp + fp + fn) if full else None,
        "lost_recall": _ratio(counts.get("lost_hits"), counts.get("lost_pixels")),
        "new_recall": _ratio(counts.get("new_hits"), counts.get("new_pixels")),
    }


def score_prediction(prediction, reference, *, label_mask=None, full_coverage=True):
    """Unified demo/API scoring helper for binary LEVIR and {0,1,2,255} manual references.

    Undefined ratios (0/0) are always returned as ``None`` (JSON ``null``), never NaN/Infinity/fake 0.
    Historical ``baseline_diff.metrics_from_counts`` stays untouched for archived benchmark scripts.
    """
    if label_mask is not None:
        counts = change_counts_with_ignore(prediction, label_mask, full_coverage=full_coverage)
        return counts, metrics_from_counts_with_ignore(counts)

    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    if pred.shape != ref.shape or pred.ndim != 2:
        raise ValueError(f"Prediction {pred.shape} and reference {ref.shape} must match as 2D arrays.")
    tp = int(np.count_nonzero(pred & ref))
    fn = int(np.count_nonzero(~pred & ref))
    fp = int(np.count_nonzero(pred & ~ref)) if full_coverage else None
    counts = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "lost_hits": None,
        "lost_pixels": None,
        "new_hits": None,
        "new_pixels": None,
        "change_pixels": int(np.count_nonzero(ref)),
        "valid_pixels": int(ref.size),
        "excluded_pixels": 0,
        "all_excluded": int(ref.size) == 0,
        "full_coverage": bool(full_coverage),
    }
    return counts, metrics_from_counts_with_ignore(counts)


def build_scene_result(
    model,
    split,
    sample,
    before,
    after,
    *,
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
):
    """Run TinyCD + pixel-diff baseline and verify any attached reference mask without UI dependencies."""
    from baseline_diff import predict_change
    from tinycd_demo_images import mask_png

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
        "mask_png": mask_png(prediction),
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


def classify_reference_scoring_state(counts, *, full_coverage=None):
    """Return canonical UI-independent scoring mode derived from ``counts``."""
    if counts.get("all_excluded") or counts.get("valid_pixels", 1) == 0:
        return "all_excluded"
    effective_full = (
        bool(counts.get("full_coverage", counts.get("fp") is not None))
        if full_coverage is None
        else (bool(full_coverage) and bool(counts.get("full_coverage", True)))
    )
    if (not effective_full) or (counts.get("fp") is None):
        return "partial_or_unknown"
    if int(counts.get("change_pixels", 0)) > 0:
        return "has_change"
    return "no_change"


def summarize_prediction_mask(mask, *, min_region_pixels=MIN_REGION_PIXELS):
    """Return JSON-safe pixel and connected-region summary for a binary change mask."""
    pred = np.asarray(mask, dtype=bool)
    regions = count_regions(pred, min_pixels=min_region_pixels)
    total_pixels = int(pred.size)
    changed_pixels = int(regions["total_pixels"])
    return {
        "changed_pixels": changed_pixels,
        "total_pixels": total_pixels,
        "changed_ratio": (changed_pixels / total_pixels) if total_pixels else 0.0,
        "regions_min_pixels": int(min_region_pixels),
        "region_count": int(regions["count"]),
        "filtered_region_pixels": int(regions["filtered_pixels"]),
    }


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
        ("pixel_diff", "Piksel Farkı", "mean_abs_rgb > 30", result["baseline_prediction"], "ready", None),
        (
            "siamese_unet",
            "Siamese U-Net",
            "logit > 0",
            result.get("siamese_prediction"),
            result.get("siamese_status", "missing"),
            result.get("siamese_public_message"),
        ),
        ("tinycd", "TinyCD", "p > 0.5", result["prediction"], "ready", None),
    )
    for method_id, display_name, decision_rule, mask, status, reason in specs:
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
            entry["summary"] = summarize_prediction_mask(mask, min_region_pixels=min_region_pixels)
            if reference is not None:
                counts, metrics = score_prediction(
                    mask, reference, label_mask=label_mask, full_coverage=full_coverage
                )
                entry["counts"] = counts
                entry["metrics"] = metrics
                entry["scoring_state"] = classify_reference_scoring_state(counts)
        methods.append(entry)
    return methods


def load_archived_benchmark(results_root=None):
    """Read archived official LEVIR-CD test records without accessing LEVIR test imagery."""
    root = Path(results_root) if results_root is not None else (Path(__file__).resolve().parent / "results" / "tinycd")
    swap_summary = json.loads((root / "temporal_swap" / "summary.json").read_text(encoding="utf-8"))
    legacy_summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    swap_off = swap_summary["official"]
    swap_sens = swap_summary["sensitivity"]
    leg_off = legacy_summary["official"]
    leg_sens = legacy_summary["sensitivity"]
    return {
        "dataset": "LEVIR-CD",
        "split": "test",
        "official_pairs": int(swap_off["pairs"]),
        "official_patches": int(swap_off["patches"]),
        "sensitivity_pairs": int(swap_sens["pairs"]),
        "sensitivity_excluded": list(swap_sens.get("excluded", [])),
        "protocol": dict(swap_summary["protocol"]),
        "active_model": {
            "role": "default_temporal_swap",
            "name": "TinyCD (Temporal Swap, epoch 40)",
            "checkpoint_file": swap_summary["checkpoint"]["file"],
            "checkpoint_sha256": swap_summary["checkpoint"]["sha256"],
            "epoch": int(swap_summary["checkpoint"]["epoch"]),
            "official": {
                "pairs": int(swap_off["pairs"]),
                "counts": dict(swap_off["counts"]),
                "metrics": dict(swap_off["metrics"]),
            },
            "sensitivity": {
                "pairs": int(swap_sens["pairs"]),
                "counts": dict(swap_sens["counts"]),
                "metrics": dict(swap_sens["metrics"]),
            },
            "source_archive": "results/tinycd/temporal_swap/summary.json",
        },
        "legacy_model": {
            "role": "legacy_standard_audit_only",
            "name": "TinyCD (Standart eğitim, epoch 40)",
            "checkpoint_file": legacy_summary["checkpoint"]["file"],
            "checkpoint_sha256": legacy_summary["checkpoint"]["sha256"],
            "epoch": int(legacy_summary["checkpoint"]["epoch"]),
            "official": {
                "pairs": int(leg_off["pairs"]),
                "counts": dict(leg_off["counts"]),
                "metrics": dict(leg_off["metrics"]),
            },
            "sensitivity": {
                "pairs": int(leg_sens["pairs"]),
                "counts": dict(leg_sens["counts"]),
                "metrics": dict(leg_sens["metrics"]),
            },
            "source_archive": "results/tinycd/summary.json",
        },
        "methods": [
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
            {
                "id": "tinycd_temporal_swap",
                "name": "TinyCD Temporal Swap (40 epoch, p > 0,5)",
                "role": "active_default",
                "pairs": int(swap_off["pairs"]),
                "metrics": dict(swap_off["metrics"]),
            },
            {
                "id": "tinycd_legacy_standard",
                "name": "TinyCD Standart (40 epoch, p > 0,5, tarihsel)",
                "role": "legacy_reference",
                "pairs": int(leg_off["pairs"]),
                "metrics": dict(leg_off["metrics"]),
            },
        ],
    }


def check_validation_scenes(model, metadata, load_seconds):
    from baseline_diff import change_counts, metrics_from_counts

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
