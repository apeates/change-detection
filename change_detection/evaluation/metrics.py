"""Pure-NumPy change-detection metrics, pixel-diff baseline, and reference scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from change_detection.constants import MIN_REGION_PIXELS


COUNT_FIELDS: tuple[str, str, str] = ("tp", "fp", "fn")


@dataclass(frozen=True)
class ReferenceSpec:
    """Bundled reference metadata passed into scene inference and scoring."""

    has_reference: bool = True
    path: Path | None = None
    expected_sha256: str | None = None
    multiclass: bool = False
    coverage: str | None = None
    reviewed: bool | None = None
    status: str | None = None
    warning_tr: str | None = None
    scope_note_tr: str = ""


def predict_change(before, after, threshold):
    """Detect candidate changes using the mean absolute RGB difference."""
    # Convert before subtracting: unsigned RGB values would wrap around.
    delta = np.subtract(before, after, dtype=np.float32)
    return np.abs(delta).mean(axis=-1) > threshold


def change_counts(prediction, reference):
    """Count correct, false, and missed change pixels."""
    return {
        "tp": int(np.count_nonzero(prediction & reference)),
        "fp": int(np.count_nonzero(prediction & ~reference)),
        "fn": int(np.count_nonzero(~prediction & reference)),
    }


def metrics_from_counts(tp, fp, fn):
    """Compute change-class metrics; undefined scores are reported as zero."""

    def divide(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    return {
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "F1": divide(2 * tp, 2 * tp + fp + fn),
        "IoU": divide(tp, tp + fp + fn),
    }


def change_metrics(prediction, reference):
    return metrics_from_counts(**change_counts(prediction, reference))


def resampled_f1(counts, indices):
    totals = counts[indices].sum(axis=1)
    return np.array([metrics_from_counts(*row)["F1"] for row in totals.tolist()])


def count_regions(mask, min_pixels=MIN_REGION_PIXELS):
    """Count 8-connected foreground regions using fast row run-length union-find."""
    if mask.ndim != 2:
        raise ValueError("Expected a 2D boolean mask.")
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return {"count": 0, "total_pixels": 0, "filtered_pixels": 0}

    parent: list[int] = []
    sizes: list[int] = []

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> int:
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
    prev_runs: list[tuple[int, int, int]] = []
    for row_index in range(mask.shape[0]):
        starts = np.flatnonzero(diff[row_index] == 1)
        if not len(starts):
            prev_runs = []
            continue
        ends = np.flatnonzero(diff[row_index] == -1)
        curr_runs: list[tuple[int, int, int]] = []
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


def summarize_prediction_mask(mask, *, min_region_pixels=MIN_REGION_PIXELS, regions=None):
    """Return JSON-safe pixel and connected-region summary for a binary change mask."""
    pred = np.asarray(mask, dtype=bool)
    region_stats = regions if regions is not None else count_regions(pred, min_pixels=min_region_pixels)
    total_pixels = int(pred.size)
    changed_pixels = int(region_stats["total_pixels"])
    return {
        "changed_pixels": changed_pixels,
        "total_pixels": total_pixels,
        "changed_ratio": (changed_pixels / total_pixels) if total_pixels else 0.0,
        "regions_min_pixels": int(min_region_pixels),
        "region_count": int(region_stats["count"]),
        "filtered_region_pixels": int(region_stats["filtered_pixels"]),
    }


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
