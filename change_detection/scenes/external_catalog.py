"""Lightweight stdlib/JSON loader for the external NAIP demo scene catalog.

Zero torch, matplotlib, rasterio, PIL, or numpy imports. Supports:
- full catalog listing (``load_external_demo_scenes``)
- single-scene resolution reading only the target scene's annotation/metadata
  (``resolve_external_scene_record``)
- image/thumbnail path resolution reading zero annotation/metadata JSON files
  (``resolve_external_scene_image_paths``)
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Callable

from change_detection.paths import (
    CUSTOM_SCENES_CONFIG,
    CUSTOM_SCENES_ROOT,
    NAIP_ANNOTATIONS_ROOT,
    STAGE25B_LABELS_ROOT,
    STAGE25B_MANIFEST,
    default_custom_scenes_root,
    default_stage25b_labels_root,
)


DEFAULT_CUSTOM_MANIFEST = CUSTOM_SCENES_CONFIG
DEFAULT_CUSTOM_SCENES_ROOT = CUSTOM_SCENES_ROOT
DEFAULT_EVAL_MANIFEST = STAGE25B_MANIFEST
DEFAULT_LABELS_ROOT = STAGE25B_LABELS_ROOT
DEFAULT_ANNOTATION_PACKAGE_ROOT = NAIP_ANNOTATIONS_ROOT

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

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


def _read_json_file(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve_custom_root(custom_root: Path | None) -> Path:
    return Path(custom_root) if custom_root is not None else default_custom_scenes_root()


def _resolve_labels_root(labels_root: Path | None) -> Path:
    return Path(labels_root) if labels_root is not None else default_stage25b_labels_root()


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


def _build_custom_scene_record(scene: dict, custom_root: Path) -> dict:
    sid = scene["id"]
    cat = CUSTOM_CHANGE_TYPE_TO_DEMO_CATEGORY.get(
        scene.get("change_type", ""), "Yeni bina yapımı"
    )
    scene_dir = Path(custom_root) / sid
    return {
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


def _build_stage25b_scene_record(
    scene: dict,
    *,
    labels_root: Path,
    annotation_package_root: Path,
) -> dict:
    demo_cfg = scene.get("demo_catalog") or {}
    sid = scene["id"]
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

    return {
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


def load_external_demo_scenes(
    custom_manifest_path: Path = DEFAULT_CUSTOM_MANIFEST,
    custom_root: Path | None = None,
    stage25b_manifest_path: Path = DEFAULT_EVAL_MANIFEST,
    labels_root: Path | None = None,
    annotation_package_root: Path = DEFAULT_ANNOTATION_PACKAGE_ROOT,
    *,
    manifest_loader: Callable[[Path], dict] | None = None,
) -> tuple[dict, ...]:
    """Return the unified 16-scene external demo catalog without duplicating image files.

    Combines the 7 label-free NAIP scenes from ``custom_scenes.json`` (under ``custom_root``)
    and the 9 manually labeled NAIP scenes from ``stage25b_loss_eval.json`` (under ``labels_root``).
    Expected reference hashes are bound strictly to tracked ``annotation.json`` under
    ``annotation_package_root`` rather than mutable local metadata.
    """
    read_manifest = manifest_loader or _read_json_file
    resolved_custom_root = _resolve_custom_root(custom_root)
    resolved_labels_root = _resolve_labels_root(labels_root)
    unified: list[dict] = []
    seen_ids: set[str] = set()

    custom_path = Path(custom_manifest_path)
    if custom_path.is_file():
        custom_data = read_manifest(custom_path)
        for scene in custom_data.get("scenes", ()):
            sid = scene["id"]
            if sid in seen_ids:
                raise ValueError(f"Duplicate external demo scene id: {sid}")
            seen_ids.add(sid)
            unified.append(_build_custom_scene_record(scene, resolved_custom_root))

    s25_path = Path(stage25b_manifest_path)
    if s25_path.is_file():
        s25_data = read_manifest(s25_path)
        for scene in s25_data.get("scenes", ()):
            demo_cfg = scene.get("demo_catalog") or {}
            if not demo_cfg.get("included", False):
                continue
            sid = scene["id"]
            if sid in seen_ids:
                raise ValueError(f"Duplicate external demo scene id across manifests: {sid}")
            seen_ids.add(sid)
            unified.append(
                _build_stage25b_scene_record(
                    scene,
                    labels_root=resolved_labels_root,
                    annotation_package_root=annotation_package_root,
                )
            )

    return tuple(unified)


def resolve_external_scene_record(
    scene_id: str,
    *,
    custom_manifest_path: Path = DEFAULT_CUSTOM_MANIFEST,
    custom_root: Path | None = None,
    stage25b_manifest_path: Path = DEFAULT_EVAL_MANIFEST,
    labels_root: Path | None = None,
    annotation_package_root: Path = DEFAULT_ANNOTATION_PACKAGE_ROOT,
    manifest_loader: Callable[[Path], dict] | None = None,
) -> dict | None:
    """Resolve a single external scene by ID, reading only that scene's annotation/metadata JSON."""
    read_manifest = manifest_loader or _read_json_file
    resolved_custom_root = _resolve_custom_root(custom_root)
    resolved_labels_root = _resolve_labels_root(labels_root)

    custom_path = Path(custom_manifest_path)
    if custom_path.is_file():
        custom_data = read_manifest(custom_path)
        for scene in custom_data.get("scenes", ()):
            if scene.get("id") == scene_id:
                return _build_custom_scene_record(scene, resolved_custom_root)

    s25_path = Path(stage25b_manifest_path)
    if s25_path.is_file():
        s25_data = read_manifest(s25_path)
        for scene in s25_data.get("scenes", ()):
            demo_cfg = scene.get("demo_catalog") or {}
            if not demo_cfg.get("included", False):
                continue
            if scene.get("id") == scene_id:
                return _build_stage25b_scene_record(
                    scene,
                    labels_root=resolved_labels_root,
                    annotation_package_root=annotation_package_root,
                )
    return None


def resolve_external_scene_image_paths(
    scene_id: str,
    *,
    custom_manifest_path: Path = DEFAULT_CUSTOM_MANIFEST,
    custom_root: Path | None = None,
    stage25b_manifest_path: Path = DEFAULT_EVAL_MANIFEST,
    labels_root: Path | None = None,
    manifest_loader: Callable[[Path], dict] | None = None,
) -> tuple[Path, Path] | None:
    """Resolve (t1_path, t2_path) for an external scene with zero annotation/metadata JSON reads."""
    read_manifest = manifest_loader or _read_json_file
    resolved_custom_root = _resolve_custom_root(custom_root)
    resolved_labels_root = _resolve_labels_root(labels_root)

    custom_path = Path(custom_manifest_path)
    if custom_path.is_file():
        custom_data = read_manifest(custom_path)
        for scene in custom_data.get("scenes", ()):
            if scene.get("id") == scene_id:
                scene_dir = resolved_custom_root / scene_id
                return scene_dir / "t1.png", scene_dir / "t2.png"

    s25_path = Path(stage25b_manifest_path)
    if s25_path.is_file():
        s25_data = read_manifest(s25_path)
        for scene in s25_data.get("scenes", ()):
            demo_cfg = scene.get("demo_catalog") or {}
            if not demo_cfg.get("included", False):
                continue
            if scene.get("id") == scene_id:
                scene_dir = resolved_labels_root / scene_id
                return scene_dir / "t1.png", scene_dir / "t2.png"
    return None
