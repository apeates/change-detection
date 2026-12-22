"""Reusable preparation, geographic independence, and verification tools for Stage 2.5B.

Reuses ``prepare_custom_scenes.py`` for COG reading/staging/hashing and stays strictly
compatible with ``tinycd_loss_masks.py`` metadata and mask conventions. Never runs
change-detection inference and never creates ``freeze.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CUSTOM_MANIFEST = REPO_ROOT / "custom_scenes.json"
DEFAULT_CUSTOM_SCENES_ROOT = REPO_ROOT / "artifacts" / "custom_scenes"
DEFAULT_EVAL_MANIFEST = REPO_ROOT / "stage25b_loss_eval.json"
DEFAULT_LABELS_ROOT = REPO_ROOT / "runs" / "stage25" / "labels"
DEFAULT_ANNOTATION_PACKAGE_ROOT = REPO_ROOT / "data" / "annotations" / "naip"

STAGE25_PRIMARY_CHECKPOINT = REPO_ROOT / "artifacts" / "tinycd" / "epoch_40-485be246.pt"
STAGE25_PRIMARY_SHA256 = "d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b"
STAGE25_PRIMARY_EPOCH = 40

MAX_ALIGNMENT_SHIFT_PX = 1.2
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ALLOWED_SCENARIO_BUCKETS = frozenset({
    "small_loss",
    "medium_loss",
    "large_loss",
    "mixed_change",
})
DEMO_CATEGORIES_TR = (
    "Yeni bina yapımı",
    "Küçük ölçekli bina kaybı",
    "Orta ve büyük ölçekli yıkım",
    "Karma değişim (yapım ve yıkım)",
    "Değişim olmayan kontrol örnekleri",
)
CUSTOM_CHANGE_TYPE_TO_DEMO_CATEGORY = {
    "new_building_construction": "Yeni bina yapımı",
    "missing_structures_observed": "Küçük ölçekli bina kaybı",
    "verified_building_demolition": "Orta ve büyük ölçekli yıkım",
    "stable_buildings_seasonal_shadow": "Değişim olmayan kontrol örnekleri",
}
BUCKET_TO_DEMO_CATEGORY = {
    "small_loss": "Küçük ölçekli bina kaybı",
    "medium_loss": "Orta ve büyük ölçekli yıkım",
    "large_loss": "Orta ve büyük ölçekli yıkım",
    "mixed_change": "Karma değişim (yapım ve yıkım)",
}
ALLOWED_DEMO_ROLES = frozenset({
    "visual_demo_with_manual_reference_not_blind_benchmark",
})
ALLOWED_REFERENCE_COVERAGES = frozenset({"full_frame", "partial", "unknown"})
ALLOWED_EVIDENCE_TYPES = frozenset({
    "verified_demolition",
    "missing_structures_observed",
    "mixed_verified_demolition_and_new",
    "mixed_missing_and_new_observed",
})
EXCLUDED_STATES = frozenset({"tx", "texas"})
# Conservative outer envelope of Texas to block any LEVIR-CD geographic overlap using metadata only.
TEXAS_BBOX_WGS84 = (-106.65, 25.83, -93.50, 36.51)

TINYCD_LOSS_MASKS_REQUIRED_KEYS = (
    "source",
    "license",
    "bbox",
    "t1_date",
    "t2_date",
    "alignment",
    "reviewer",
    "group",
)
VALID_MASK_CODES = (0, 1, 2, 255)
ANNOTATION_METADATA_KEYS = (
    "labeling_status",
    "labeling_method",
    "labeler",
    "qa_auditor",
    "qa_status",
    "qa_notes",
    "labeled_counts",
    "label_pixel_summary",
)


def bboxes_overlap(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> bool:
    """Return True if two [west, south, east, north] boxes have positive intersection area."""
    ax0, ay0, ax1, ay1 = (float(v) for v in box_a)
    bx0, by0, bx1, by1 = (float(v) for v in box_b)
    return (ax0 < bx1) and (bx0 < ax1) and (ay0 < by1) and (by0 < ay1)


def verify_primary_checkpoint_safe(checkpoint: Path | None = None) -> dict:
    """Verify SHA-256, epoch 40, and strict TinyCD architecture load without running inference."""
    import tinycd_demo as td

    path = Path(checkpoint) if checkpoint is not None else STAGE25_PRIMARY_CHECKPOINT
    model, metadata = td.load_verified_model(
        path, STAGE25_PRIMARY_SHA256, expected_epoch=STAGE25_PRIMARY_EPOCH
    )
    return {
        **metadata,
        "param_count": int(sum(p.numel() for p in model.parameters())),
    }


def apply_rigid_subpixel_shift(arr: np.ndarray, sample_dx: float, sample_dy: float) -> np.ndarray:
    """Apply deterministic bilinear sub-pixel rigid translation with reflect padding.

    Output pixel (x, y) samples input at (x + sample_dx, y + sample_dy), shifting image
    content by (-sample_dx, -sample_dy) without introducing black borders.
    """
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected HxWx3 uint8 RGB array, got {arr.shape} {arr.dtype}")
    pad = max(4, int(np.ceil(max(abs(sample_dx), abs(sample_dy)))) + 2)
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    h, w = arr.shape[:2]
    shifted = Image.fromarray(padded, mode="RGB").transform(
        (w, h),
        Image.Transform.AFFINE,
        (1.0, 0.0, pad + float(sample_dx), 0.0, 1.0, pad + float(sample_dy)),
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(shifted, dtype=np.uint8)


def fft_gradient_shift(img1: np.ndarray, img2: np.ndarray) -> tuple[float, float, float]:
    """Estimate sub-pixel (dy, dx, euclidean_px) shift using Hanning-windowed gradient FFT."""
    if img1.shape != img2.shape or img1.ndim != 3:
        raise ValueError(f"Expected matching RGB arrays, got {img1.shape} and {img2.shape}")
    g1 = img1.astype(np.float64).mean(axis=2)
    g2 = img2.astype(np.float64).mean(axis=2)
    gy1, gx1 = np.gradient(g1)
    gy2, gx2 = np.gradient(g2)
    m1 = np.hypot(gx1, gy1)
    m2 = np.hypot(gx2, gy2)
    h, w = m1.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f1 = np.fft.fft2((m1 - m1.mean()) * win)
    f2 = np.fft.fft2((m2 - m2.mean()) * win)
    cross = f1 * np.conj(f2)
    cross /= np.abs(cross) + 1e-12
    corr = np.fft.ifft2(cross).real
    py, px = (int(v) for v in np.unravel_index(np.argmax(corr), corr.shape))

    def _subpix(arr: np.ndarray, idx: int, size: int) -> float:
        prev_v = arr[(idx - 1) % size]
        curr_v = arr[idx]
        next_v = arr[(idx + 1) % size]
        denom = prev_v - 2.0 * curr_v + next_v
        offset = 0.5 * (prev_v - next_v) / denom if abs(denom) > 1e-12 else 0.0
        val = idx + offset
        if val > size / 2.0:
            val -= size
        return float(val)

    dy = _subpix(corr[:, px], py, h)
    dx = _subpix(corr[py, :], px, w)
    return dy, dx, float(np.hypot(dy, dx))


def summarize_label_mask(label: np.ndarray) -> dict:
    """Validate an 8-bit (0/1/2/255) label mask and summarize pixel counts and uncertain ratio."""
    if not isinstance(label, np.ndarray) or label.ndim != 2 or label.dtype != np.uint8:
        raise ValueError("Expected 2D uint8 grayscale label mask")
    if not np.isin(label, VALID_MASK_CODES).all():
        unexpected = sorted(int(v) for v in np.unique(label) if int(v) not in VALID_MASK_CODES)
        raise ValueError(f"Unexpected mask codes: {unexpected}")
    total = int(label.size)
    counts = {str(code): int((label == code).sum()) for code in VALID_MASK_CODES}
    evaluable = total - counts["255"]
    if evaluable <= 0:
        raise ValueError("Mask contains zero evaluable pixels")
    return {
        "total_pixels": total,
        "evaluable_pixels": evaluable,
        "class_pixels": counts,
        "uncertain_ratio": counts["255"] / total,
    }


def validate_loss_eval_manifest(
    manifest: dict,
    existing_custom_manifest: dict | None = None,
    require_hashes: bool = True,
) -> list[str]:
    """Validate Stage 2.5B manifest rules; return list of error strings (empty when valid)."""
    errors: list[str] = []
    scenes = manifest.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        return ["Manifest must define a non-empty 'scenes' list"]

    custom_scenes = (existing_custom_manifest or {}).get("scenes", [])
    custom_ids = {s["id"] for s in custom_scenes}
    custom_boxes = [(s["id"], s["wgs84_bbox"]) for s in custom_scenes if "wgs84_bbox" in s]

    seen_ids: set[str] = set()
    accepted_boxes: list[tuple[str, str, list[float]]] = []

    for scene in scenes:
        sid = str(scene.get("id", "")).strip()
        if not sid:
            errors.append("Scene missing non-empty 'id'")
            continue
        if sid in seen_ids:
            errors.append(f"{sid}: duplicate scene id")
        seen_ids.add(sid)
        if sid in custom_ids:
            errors.append(f"{sid}: overlaps existing custom_scenes.json id")

        for key in TINYCD_LOSS_MASKS_REQUIRED_KEYS:
            if not scene.get(key):
                errors.append(f"{sid}: missing required tinycd_loss_masks field '{key}'")

        if scene.get("reviewed") is not False:
            errors.append(f"{sid}: reviewed must remain False until human inspection is completed")

        state = str(scene.get("state", "")).strip().lower()
        if state in EXCLUDED_STATES:
            errors.append(f"{sid}: Texas is excluded to guarantee LEVIR-CD independence")

        scenario = scene.get("scenario_bucket")
        if scenario not in ALLOWED_SCENARIO_BUCKETS:
            errors.append(f"{sid}: invalid scenario_bucket '{scenario}'")

        evidence_type = scene.get("evidence_type")
        if evidence_type not in ALLOWED_EVIDENCE_TYPES:
            errors.append(f"{sid}: invalid evidence_type '{evidence_type}'")

        t1_date = str(scene.get("t1_date", ""))
        t2_date = str(scene.get("t2_date", ""))
        if not DATE_RE.match(t1_date) or not DATE_RE.match(t2_date) or t1_date >= t2_date:
            errors.append(f"{sid}: invalid chronology ({t1_date} -> {t2_date})")

        bbox = scene.get("bbox")
        utm_bbox = scene.get("utm_bbox")
        crs = scene.get("crs")
        if isinstance(bbox, list) and len(bbox) == 4:
            if bboxes_overlap(bbox, TEXAS_BBOX_WGS84):
                errors.append(f"{sid}: WGS84 bbox intersects excluded Texas envelope")
            for cid, cbox in custom_boxes:
                if bboxes_overlap(bbox, cbox):
                    errors.append(f"{sid}: WGS84 bbox overlaps existing custom scene '{cid}'")
            for prev_id, prev_group, prev_box in accepted_boxes:
                if bboxes_overlap(bbox, prev_box):
                    errors.append(f"{sid}: WGS84 bbox overlaps sibling scene '{prev_id}' (group={prev_group})")
            accepted_boxes.append((sid, str(scene.get("group", "")), bbox))
        else:
            errors.append(f"{sid}: bbox must be [west, south, east, north]")

        if isinstance(utm_bbox, list) and len(utm_bbox) == 4 and crs:
            from rasterio.crs import CRS
            from rasterio.warp import transform_bounds

            width = int(scene.get("width", 0))
            height = int(scene.get("height", 0))
            res = float(scene.get("target_resolution_m", 0.0))
            minx, miny, maxx, maxy = (float(v) for v in utm_bbox)
            if res <= 0 or round((maxx - minx) / res) != width or round((maxy - miny) / res) != height:
                errors.append(f"{sid}: utm_bbox does not match {width}x{height} @ {res} m/px")
            expected_wgs = [
                round(v, 6)
                for v in transform_bounds(CRS.from_string(crs), CRS.from_epsg(4326), minx, miny, maxx, maxy)
            ]
            if isinstance(bbox, list) and len(bbox) == 4:
                max_diff = max(abs(float(a) - float(b)) for a, b in zip(bbox, expected_wgs, strict=True))
                if max_diff > 1e-5:
                    errors.append(f"{sid}: bbox {bbox} differs from transform_bounds {expected_wgs}")

        alignment = scene.get("alignment")
        shift = None
        if isinstance(alignment, dict):
            shift = alignment.get("measured_shift_px", {}).get("euclidean_px")
        if shift is None or float(shift) > MAX_ALIGNMENT_SHIFT_PX:
            errors.append(
                f"{sid}: alignment euclidean_px ({shift}) missing or exceeds {MAX_ALIGNMENT_SHIFT_PX} px"
            )

        if require_hashes:
            files = scene.get("files", {})
            for key in ("t1", "t2"):
                sha = str(files.get(key, {}).get("sha256", ""))
                if not SHA256_RE.match(sha):
                    errors.append(f"{sid}: missing or invalid sha256 for {key}")

        demo_cat = scene.get("demo_catalog")
        if demo_cat is not None:
            if not isinstance(demo_cat, dict):
                errors.append(f"{sid}: demo_catalog must be a dict")
            else:
                if demo_cat.get("category_tr") not in DEMO_CATEGORIES_TR:
                    errors.append(f"{sid}: invalid demo_catalog.category_tr '{demo_cat.get('category_tr')}'")
                if demo_cat.get("role") not in ALLOWED_DEMO_ROLES:
                    errors.append(f"{sid}: invalid demo_catalog.role '{demo_cat.get('role')}'")
                if demo_cat.get("reference_coverage") not in ALLOWED_REFERENCE_COVERAGES:
                    errors.append(
                        f"{sid}: invalid demo_catalog.reference_coverage '{demo_cat.get('reference_coverage')}'"
                    )
                if demo_cat.get("blind_benchmark_eligible") is not False:
                    errors.append(f"{sid}: demo-integrated scene must set blind_benchmark_eligible=False")

    return errors


def load_trusted_annotation_record(
    scene: dict,
    annotation_package_root: Path = DEFAULT_ANNOTATION_PACKAGE_ROOT,
) -> tuple[dict | None, str, str | None]:
    """Read and validate tracked annotation.json without rasterizing polygons."""
    sid = str(scene.get("id", "")).strip()
    ann_path = Path(annotation_package_root) / sid / "annotation.json"
    if not ann_path.is_file():
        return None, "reference_package_missing", "İzlenen referans paketi bulunamadı; referans doğrulaması kapalı."
    try:
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "reference_package_invalid", "İzlenen referans paketi okunamadı; referans doğrulaması kapalı."
    if not isinstance(ann, dict):
        return None, "reference_package_invalid", "İzlenen referans paketi geçersiz biçimde; referans doğrulaması kapalı."
    if ann.get("scene_id") != sid:
        return None, "reference_package_mismatch", "Referans paketindeki sahne kimliği eşleşmiyor; referans doğrulaması kapalı."
    try:
        pkg_w = int(ann.get("width", -1))
        pkg_h = int(ann.get("height", -1))
        exp_w = int(scene["width"])
        exp_h = int(scene["height"])
    except (KeyError, TypeError, ValueError):
        return None, "reference_package_mismatch", "Referans paketindeki görüntü boyutu geçersiz; referans doğrulaması kapalı."
    if pkg_w != exp_w or pkg_h != exp_h:
        return None, "reference_package_mismatch", "Referans paketindeki boyut manifest ile uyuşmuyor; referans doğrulaması kapalı."
    for stac_key in ("t1_stac_item_id", "t2_stac_item_id"):
        scene_val = str(scene.get(stac_key) or "").strip()
        pkg_val = str(ann.get(stac_key) or "").strip()
        if scene_val and pkg_val and scene_val != pkg_val:
            return None, "reference_package_mismatch", "Referans paketindeki kaynak görüntü kimliği uyuşmuyor; referans doğrulaması kapalı."
    if "reviewed" in ann and ann["reviewed"] is not None and not isinstance(ann["reviewed"], bool):
        return None, "reference_package_invalid", "Referans paketindeki inceleme alanı geçersiz; referans doğrulaması kapalı."
    files_meta = ann.get("files") if isinstance(ann.get("files"), dict) else {}
    label_meta = files_meta.get("label") if isinstance(files_meta.get("label"), dict) else {}
    label_sha = str(label_meta.get("sha256") or "").strip().lower()
    if not SHA256_RE.match(label_sha):
        return None, "reference_hash_missing", "Referans paketinde geçerli SHA-256 özeti yok; referans doğrulaması kapalı."
    return ann, "verified_package", None


def load_external_demo_scenes(
    custom_manifest_path: Path = DEFAULT_CUSTOM_MANIFEST,
    custom_root: Path = DEFAULT_CUSTOM_SCENES_ROOT,
    stage25b_manifest_path: Path = DEFAULT_EVAL_MANIFEST,
    labels_root: Path = DEFAULT_LABELS_ROOT,
    annotation_package_root: Path = DEFAULT_ANNOTATION_PACKAGE_ROOT,
) -> tuple[dict, ...]:
    """Return the unified 16-scene external demo catalog without duplicating image files.

    Combines the 7 label-free NAIP scenes from ``custom_scenes.json`` (under ``custom_root``)
    and the 9 manually labeled NAIP scenes from ``stage25b_loss_eval.json`` (under ``labels_root``).
    Expected reference hashes are bound strictly to tracked ``annotation.json`` under
    ``annotation_package_root`` rather than mutable local metadata.
    """
    unified: list[dict] = []
    seen_ids: set[str] = set()

    if Path(custom_manifest_path).is_file():
        custom_data = json.loads(Path(custom_manifest_path).read_text(encoding="utf-8"))
        for scene in custom_data.get("scenes", ()):
            sid = scene["id"]
            if sid in seen_ids:
                raise ValueError(f"Duplicate external demo scene id: {sid}")
            seen_ids.add(sid)
            cat = CUSTOM_CHANGE_TYPE_TO_DEMO_CATEGORY.get(
                scene.get("change_type", ""), "Yeni bina yapımı"
            )
            scene_dir = Path(custom_root) / sid
            unified.append(
                {
                    "id": sid,
                    "display_name_tr": scene["display_name_tr"],
                    "city": scene.get("city") or scene["display_name_tr"].split(",")[0].strip(),
                    "state": scene.get("state") or "",
                    "category_tr": cat,
                    "scenario_label_tr": scene.get("short_note_tr", cat),
                    "short_note_tr": scene.get("short_note_tr", cat),
                    "t1_date": scene["t1_date"],
                    "t2_date": scene["t2_date"],
                    "provider": scene["provider"],
                    "license": scene["license"],
                    "license_url": scene["license_url"],
                    "target_resolution_m": float(scene["target_resolution_m"]),
                    "ground_extent_m": list(scene["ground_extent_m"]),
                    "width": int(scene["width"]),
                    "height": int(scene["height"]),
                    "crs": scene["crs"],
                    "catalog_source": "custom_scenes",
                    "t1_path": scene_dir / "t1.png",
                    "t2_path": scene_dir / "t2.png",
                    "prepare_cmd": (
                        "MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl "
                        ".venv/bin/python prepare_custom_scenes.py"
                    ),
                    "has_reference": False,
                    "reference_expected": False,
                    "reference_file_exists": False,
                    "reference_path": None,
                    "reference_expected_sha256": None,
                    "reference_status": "none",
                    "reference_warning_tr": None,
                    "reference_coverage": "none",
                    "reference_source": "none",
                    "reference_reviewed": False,
                    "reference_scope_note_tr": "Referans maskesi yok (yalnızca görsel inceleme).",
                }
            )

    if Path(stage25b_manifest_path).is_file():
        s25_data = json.loads(Path(stage25b_manifest_path).read_text(encoding="utf-8"))
        for scene in s25_data.get("scenes", ()):
            demo_cfg = scene.get("demo_catalog") or {}
            if not demo_cfg.get("included", False):
                continue
            sid = scene["id"]
            if sid in seen_ids:
                raise ValueError(f"Duplicate external demo scene id across manifests: {sid}")
            seen_ids.add(sid)
            cat = demo_cfg.get("category_tr") or BUCKET_TO_DEMO_CATEGORY[scene["scenario_bucket"]]
            scene_dir = Path(labels_root) / sid
            ref_path = scene_dir / "label.png"
            ref_exists = ref_path.is_file()

            trusted_ann, pkg_status, pkg_warning = load_trusted_annotation_record(
                scene, annotation_package_root=annotation_package_root
            )
            trusted_sha = (
                str(trusted_ann["files"]["label"]["sha256"]).lower()
                if trusted_ann is not None
                else None
            )

            # Inspect local metadata only for conflict detection and honest review warnings;
            # NEVER trust mutable local metadata to supply the expected mask SHA-256.
            local_meta = None
            local_meta_corrupt = False
            local_meta_path = scene_dir / "metadata.json"
            if local_meta_path.is_file():
                try:
                    parsed_local = json.loads(local_meta_path.read_text(encoding="utf-8"))
                    if isinstance(parsed_local, dict):
                        local_meta = parsed_local
                    else:
                        local_meta_corrupt = True
                except (OSError, ValueError):
                    local_meta_corrupt = True

            raw_cov = demo_cfg.get("reference_coverage")
            if raw_cov not in ALLOWED_REFERENCE_COVERAGES and trusted_ann is not None:
                pkg_cov = (trusted_ann.get("demo_usage") or {}).get("reference_coverage")
                if pkg_cov in ALLOWED_REFERENCE_COVERAGES:
                    raw_cov = pkg_cov
            coverage = raw_cov if raw_cov in ALLOWED_REFERENCE_COVERAGES else "unknown"

            pkg_reviewed = bool(trusted_ann.get("reviewed", False)) if trusted_ann is not None else False
            reviewed = pkg_reviewed
            warnings_tr: list[str] = []
            if local_meta_corrupt:
                warnings_tr.append("Yerel metadata okunamadı; güvenilir izlenen paket kaydı esas alındı.")

            ref_status = "ready"
            if trusted_ann is None:
                ref_status = pkg_status
                if pkg_warning:
                    warnings_tr.append(pkg_warning)
            else:
                local_files = (local_meta.get("files") if isinstance(local_meta, dict) else None) or {}
                local_label_entry = local_files.get("label") if isinstance(local_files, dict) else None
                local_sha = (
                    str(local_label_entry.get("sha256") or "").strip().lower()
                    if isinstance(local_label_entry, dict)
                    else ""
                )
                if local_sha and local_sha != trusted_sha:
                    ref_status = "reference_metadata_conflict"
                    warnings_tr.append(
                        "Yerel metadata etiket özeti izlenen paketle çelişiyor; referans değerlendirmesi kapatıldı."
                    )
                elif not ref_exists:
                    ref_status = "reference_file_missing"
                    warnings_tr.append(
                        "Yerel referans maskesi bulunamadı; geri yükleme komutuyla yenilenebilir."
                    )

                if isinstance(local_meta, dict) and "reviewed" in local_meta:
                    local_rev = local_meta.get("reviewed")
                    if not isinstance(local_rev, bool):
                        warnings_tr.append("Yerel inceleme alanı geçersiz; insan onayı varsayılmadı.")
                    elif local_rev != pkg_reviewed:
                        warnings_tr.append(
                            "Yerel inceleme durumu izlenen paketle farklı; paket kaydı esas alındı."
                        )

            ref_source = (
                "project_agent_qa_unreviewed" if not reviewed else "project_human_reviewed"
            )
            ref_expected = True
            ref_ready = ref_status == "ready" and ref_exists and trusted_sha is not None
            if coverage == "full_frame":
                review_suffix = (
                    "İnsan incelemesi tamamlanmamıştır (reviewed=false, ajan + bağımsız QA referansı); "
                    "resmi LEVIR-CD test sonucu değildir."
                    if not reviewed
                    else "Proje içi tam kare referansı (resmi LEVIR-CD test sonucu değildir)."
                )
                scope_note = (
                    "Proje kapsamında tüm karede üretilmiş manuel piksel referansı "
                    f"(0 sabit, 1 kayıp yapı, 2 yeni yapı, 255 belirsiz / hariç). {review_suffix}"
                )
            elif coverage == "partial":
                scope_note = (
                    "Kısmi proje referansı; etiketsiz alanlar yanlış alarm sayılmaz, "
                    "FP/Precision/F1/IoU kapatılmıştır."
                )
            else:
                scope_note = (
                    "Kapsamı doğrulanmamış proje referansı (coverage=unknown); "
                    "etiketsiz alanlar yanlış alarm sayılmaz, FP/Precision/F1/IoU kapatılmıştır."
                )

            unified.append(
                {
                    "id": sid,
                    "display_name_tr": scene["display_name_tr"],
                    "city": scene["city"],
                    "state": scene["state"],
                    "category_tr": cat,
                    "scenario_label_tr": demo_cfg.get("short_note_tr") or scene.get("short_note_tr", cat),
                    "short_note_tr": demo_cfg.get("short_note_tr") or scene.get("short_note_tr", cat),
                    "t1_date": scene["t1_date"],
                    "t2_date": scene["t2_date"],
                    "provider": scene["source"],
                    "license": scene["license"],
                    "license_url": scene["license_url"],
                    "target_resolution_m": float(scene["target_resolution_m"]),
                    "ground_extent_m": list(scene["ground_extent_m"]),
                    "width": int(scene["width"]),
                    "height": int(scene["height"]),
                    "crs": scene["crs"],
                    "catalog_source": "stage25b_loss_eval",
                    "t1_path": scene_dir / "t1.png",
                    "t2_path": scene_dir / "t2.png",
                    "prepare_cmd": (
                        "MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl "
                        ".venv/bin/python stage25b_loss_eval.py"
                    ),
                    "has_reference": ref_ready,
                    "reference_expected": ref_expected,
                    "reference_file_exists": ref_exists,
                    "reference_path": ref_path if ref_expected else None,
                    "reference_expected_sha256": trusted_sha,
                    "reference_status": ref_status,
                    "reference_warning_tr": " ".join(warnings_tr) if warnings_tr else None,
                    "reference_coverage": coverage if ref_expected else "none",
                    "reference_source": ref_source if ref_expected else "none",
                    "reference_reviewed": reviewed,
                    "reference_scope_note_tr": scope_note,
                }
            )

    return tuple(unified)


def build_scene_metadata(
    scene: dict,
    t1_sha: str,
    t2_sha: str,
    src_info: dict | None = None,
    existing_meta: dict | None = None,
) -> dict:
    """Build tinycd_loss_masks-compatible metadata.json while preserving existing review & annotations."""
    record = json.loads(json.dumps(scene))
    record["reviewed"] = False
    if existing_meta is not None:
        if not isinstance(existing_meta, dict):
            raise ValueError(f"Expected existing metadata dict, got {type(existing_meta).__name__}")
        if "reviewed" in existing_meta and existing_meta["reviewed"] is not None:
            if not isinstance(existing_meta["reviewed"], bool):
                raise ValueError(
                    f"Existing metadata 'reviewed' must be bool, got {type(existing_meta['reviewed']).__name__}"
                )
            record["reviewed"] = existing_meta["reviewed"]
        for key in ANNOTATION_METADATA_KEYS:
            if key in existing_meta and existing_meta[key] is not None:
                record[key] = json.loads(json.dumps(existing_meta[key]))
        if existing_meta.get("reviewer"):
            if not isinstance(existing_meta["reviewer"], str):
                raise ValueError("Existing metadata 'reviewer' must be str")
            record["reviewer"] = existing_meta["reviewer"]
        existing_files = existing_meta.get("files")
        if existing_files is not None:
            if not isinstance(existing_files, dict):
                raise ValueError("Existing metadata 'files' must be dict")
            files_out = record.setdefault("files", {})
            for key in ("label", "polygons"):
                if isinstance(existing_files.get(key), dict):
                    files_out[key] = json.loads(json.dumps(existing_files[key]))
    record.setdefault("files", {}).setdefault("t1", {})["sha256"] = t1_sha
    record.setdefault("files", {}).setdefault("t2", {})["sha256"] = t2_sha
    if src_info is not None:
        record["source_raster_verification"] = src_info
    return record


def write_preview_images(
    t1_arr: np.ndarray,
    t2_arr: np.ndarray,
    out_dir: Path,
    t1_label: str,
    t2_label: str,
    cell: int = 40,
) -> tuple[Path, Path]:
    """Write side-by-side before/after and 40 px checkerboard inspection PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = t1_arr.shape[:2]
    pad = 12
    header = 34
    pair_img = Image.new("RGB", (w * 2 + pad * 3, h + header + pad), (24, 27, 32))
    pair_img.paste(Image.fromarray(t1_arr, mode="RGB"), (pad, header))
    pair_img.paste(Image.fromarray(t2_arr, mode="RGB"), (w + pad * 2, header))
    draw = ImageDraw.Draw(pair_img)
    draw.text((pad, 10), t1_label, fill=(243, 245, 248))
    draw.text((w + pad * 2, 10), t2_label, fill=(243, 245, 248))
    pair_path = out_dir / "pair.png"
    pair_img.save(pair_path, format="PNG", compress_level=6)

    yy, xx = np.indices((h, w))
    mask = (((yy // cell) + (xx // cell)) % 2) == 0
    checker = np.where(mask[..., None], t1_arr, t2_arr).astype(np.uint8)
    checker_path = out_dir / "checker.png"
    Image.fromarray(checker, mode="RGB").save(checker_path, format="PNG", compress_level=6)
    return pair_path, checker_path


def _stage_json(record: dict, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f"{target_path.stem}.",
            suffix=".tmp.json",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        return tmp_path
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def prepare_loss_eval_scenes(
    manifest_path: Path = DEFAULT_EVAL_MANIFEST,
    labels_root: Path = DEFAULT_LABELS_ROOT,
    scene_ids: list[str] | None = None,
    force: bool = False,
    check_only: bool = False,
    preview_root: Path | None = None,
) -> dict[str, dict]:
    """Download/stage/verify Stage 2.5B scenes under runs/stage25/labels/<id>/."""
    import prepare_custom_scenes as pcs

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    scenes = manifest["scenes"]
    if scene_ids:
        wanted = set(scene_ids)
        scenes = [s for s in scenes if s["id"] in wanted]
        missing = wanted - {s["id"] for s in scenes}
        if missing:
            raise ValueError(f"Unknown scene id(s): {sorted(missing)}")

    results: dict[str, dict] = {}
    sas_token: str | None = None

    for scene in scenes:
        sid = scene["id"]
        scene_dir = Path(labels_root) / sid
        t1_path = scene_dir / "t1.png"
        t2_path = scene_dir / "t2.png"
        meta_path = scene_dir / "metadata.json"

        ready, reason = pcs.is_scene_ready(scene, output_root=labels_root, verify_hash=True)
        if ready and not force:
            results[sid] = {
                "status": "skipped_verified",
                "t1_sha256": pcs.sha256_file(t1_path),
                "t2_sha256": pcs.sha256_file(t2_path),
            }
            print(f"[SKIP] {sid}: already verified (SHA-256 match, no network call)")
            continue

        if check_only:
            results[sid] = {"status": "failed_check", "reason": reason}
            print(f"[FAIL] {sid}: {reason}")
            continue

        if sas_token is None:
            sas_token = pcs._fetch_naip_sas_token()

        t1_arr, t1_info = pcs._read_aligned_cog_rgb(
            asset_url=scene["t1_asset_url"],
            sas_token=sas_token,
            crs_code=scene["crs"],
            utm_bbox=scene["utm_bbox"],
            width=int(scene["width"]),
            height=int(scene["height"]),
            resolution=float(scene["target_resolution_m"]),
        )
        t2_arr, t2_info = pcs._read_aligned_cog_rgb(
            asset_url=scene["t2_asset_url"],
            sas_token=sas_token,
            crs_code=scene["crs"],
            utm_bbox=scene["utm_bbox"],
            width=int(scene["width"]),
            height=int(scene["height"]),
            resolution=float(scene["target_resolution_m"]),
        )

        correction = (scene.get("alignment") or {}).get("correction")
        if isinstance(correction, dict) and correction.get("type") == "rigid_subpixel_translation_bilinear_reflect":
            orig_backup_rel = correction.get("original_t2_backup_path")
            if orig_backup_rel:
                orig_backup_path = REPO_ROOT / orig_backup_rel
                orig_tmp, orig_sha = pcs._stage_deterministic_png(t2_arr, orig_backup_path)
                expected_orig = str(correction.get("original_t2_sha256", "")).lower()
                if expected_orig and orig_sha != expected_orig:
                    orig_tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"{sid} original t2 SHA-256 mismatch: {orig_sha} != {expected_orig}")
                orig_tmp.replace(orig_backup_path)
            t2_arr = apply_rigid_subpixel_shift(
                t2_arr,
                sample_dx=float(correction["t2_sample_dx_px"]),
                sample_dy=float(correction["t2_sample_dy_px"]),
            )

        t1_tmp: Path | None = None
        t2_tmp: Path | None = None
        meta_tmp: Path | None = None
        try:
            t1_tmp, t1_sha = pcs._stage_deterministic_png(t1_arr, t1_path)
            t2_tmp, t2_sha = pcs._stage_deterministic_png(t2_arr, t2_path)
            expected_t1 = str(scene.get("files", {}).get("t1", {}).get("sha256", "")).lower()
            expected_t2 = str(scene.get("files", {}).get("t2", {}).get("sha256", "")).lower()
            if expected_t1 and t1_sha != expected_t1:
                raise RuntimeError(f"{sid} t1.png SHA-256 mismatch: {t1_sha} != {expected_t1}")
            if expected_t2 and t2_sha != expected_t2:
                raise RuntimeError(f"{sid} t2.png SHA-256 mismatch: {t2_sha} != {expected_t2}")

            existing_meta = None
            if meta_path.is_file():
                try:
                    existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f"{sid}: existing metadata.json is unreadable or corrupt; refusing to overwrite: {exc}"
                    ) from exc
                if not isinstance(existing_meta, dict):
                    raise RuntimeError(
                        f"{sid}: existing metadata.json must be a JSON object; refusing to overwrite"
                    )
            meta_record = build_scene_metadata(
                scene,
                t1_sha=t1_sha,
                t2_sha=t2_sha,
                src_info={"t1": t1_info, "t2": t2_info},
                existing_meta=existing_meta,
            )
            meta_tmp = _stage_json(meta_record, meta_path)
            t1_tmp.replace(t1_path)
            t1_tmp = None
            t2_tmp.replace(t2_path)
            t2_tmp = None
            meta_tmp.replace(meta_path)
            meta_tmp = None
        finally:
            for leftover in (t1_tmp, t2_tmp, meta_tmp):
                if leftover is not None:
                    leftover.unlink(missing_ok=True)

        if preview_root is not None:
            write_preview_images(
                t1_arr,
                t2_arr,
                Path(preview_root) / sid,
                f"{sid} T1 ({scene['t1_date']})",
                f"{sid} T2 ({scene['t2_date']})",
            )

        results[sid] = {"status": "prepared", "t1_sha256": t1_sha, "t2_sha256": t2_sha}
        print(f"[PREP] {sid}: verified and staged under {scene_dir}")

    return results


def main(argv: list[str] | None = None) -> int:
    import certifi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_EVAL_MANIFEST)
    parser.add_argument("--labels-root", type=Path, default=DEFAULT_LABELS_ROOT)
    parser.add_argument("--preview-root", type=Path, default=None)
    parser.add_argument("--scene", action="append", dest="scenes")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
    results = prepare_loss_eval_scenes(
        manifest_path=args.manifest,
        labels_root=args.labels_root,
        scene_ids=args.scenes,
        force=args.force,
        check_only=args.check_only,
        preview_root=args.preview_root,
    )
    failed = [sid for sid, info in results.items() if info["status"] == "failed_check"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
