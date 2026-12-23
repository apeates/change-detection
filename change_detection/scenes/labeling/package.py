"""Portable NAIP annotation package export, SHA-256 verification, and atomic restore."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from change_detection.paths import NAIP_ANNOTATIONS_ROOT
from change_detection.scenes import prepare_custom_scenes as pcs
from change_detection.scenes import stage25b_loss_eval as s25b
from change_detection.scenes import tinycd_loss_masks as tlm
from change_detection.scenes.labeling.geometry import (
    normalize_geojson_rfc7946,
    rasterize_polygons,
    validate_polygons_geojson,
)
from change_detection.scenes.labeling.review import _atomic_write_text


DEFAULT_ANNOTATION_PACKAGE_ROOT = NAIP_ANNOTATIONS_ROOT

PORTABLE_CLASS_MAP = {
    "0": "unchanged_or_non_target",
    "1": "lost_building",
    "2": "new_building",
    "255": "uncertain_excluded",
}
_LOCAL_PATH_RE = re.compile(r"(/Users/|/home/|[A-Za-z]:\\)")
_SENSITIVE_QUERY_RE = re.compile(r"[?&](?:sig|se|sp|sv|sr|token|api_key)=", re.IGNORECASE)

_UNLABELED_PLACEHOLDERS: dict[str, set] = {
    "labeling_status": {None, "", "stage_25b1_imagery_selected_awaiting_approval"},
    "labeling_method": {None, "", "pending_stage_25b2"},
    "labeler": {None, "", "pending_stage_25b2"},
    "qa_auditor": {None, "", "pending_independent_qa"},
    "qa_status": {None, "", "pending_independent_qa"},
    "reviewer": {None, "", "pending_human_review"},
    "qa_notes": {None, ""},
}
_METADATA_FIELD_TYPES: dict[str, type] = {
    "reviewed": bool,
    "reviewer": str,
    "qa_notes": str,
    "qa_auditor": str,
    "qa_status": str,
    "labeling_status": str,
    "labeling_method": str,
    "labeler": str,
    "labeled_counts": dict,
    "label_pixel_summary": dict,
}


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f"{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        tmp_path.replace(target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _assert_no_sensitive_strings(text: str, label: str) -> None:
    path_hit = _LOCAL_PATH_RE.search(text)
    if path_hit:
        raise ValueError(f"{label}: contains local filesystem path ({path_hit.group(0)!r})")
    query_hit = _SENSITIVE_QUERY_RE.search(text)
    if query_hit:
        raise ValueError(f"{label}: contains signed URL or credential query ({query_hit.group(0)!r})")


def _select_manifest_scenes(manifest_path: Path, scene_ids: list[str] | None = None) -> list[dict]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    scenes = list(manifest.get("scenes") or [])
    if scene_ids:
        wanted = set(scene_ids)
        selected = [s for s in scenes if s["id"] in wanted]
        missing = wanted - {s["id"] for s in selected}
        if missing:
            raise ValueError(f"Unknown scene id(s): {sorted(missing)}")
        return selected
    return scenes


def export_portable_annotations(
    labels_root: Path = s25b.DEFAULT_LABELS_ROOT,
    package_root: Path = DEFAULT_ANNOTATION_PACKAGE_ROOT,
    manifest_path: Path = s25b.DEFAULT_EVAL_MANIFEST,
    scene_ids: list[str] | None = None,
) -> dict[str, dict]:
    """Export tracked portable NAIP annotations (polygons, mask, streamlined metadata) without touching originals."""
    labels_root = Path(labels_root)
    package_root = Path(package_root)
    scenes = _select_manifest_scenes(manifest_path, scene_ids)
    results: dict[str, dict] = {}

    for entry in scenes:
        sid = entry["id"]
        src_dir = labels_root / sid
        src_label = src_dir / "label.png"
        src_geojson = src_dir / "polygons.geojson"
        src_meta_path = src_dir / "metadata.json"
        for req in (src_label, src_geojson, src_meta_path):
            if not req.is_file():
                raise FileNotFoundError(f"{sid}: missing source annotation file {req}")

        meta = json.loads(src_meta_path.read_text(encoding="utf-8"))
        license_text = str(meta.get("license") or entry.get("license") or "")
        if "public domain" not in license_text.lower():
            raise ValueError(f"{sid}: refusing export for non-public-domain license ({license_text!r})")

        width = int(meta["width"])
        height = int(meta["height"])
        src_geojson_bytes = src_geojson.read_bytes()
        src_geojson_sha = pcs.sha256_file(src_geojson)
        src_label_bytes = src_label.read_bytes()
        src_label_sha = pcs.sha256_file(src_label)

        raw_geojson = json.loads(src_geojson_bytes.decode("utf-8"))
        normalized_geojson, rfc7946_changed = normalize_geojson_rfc7946(raw_geojson)
        errs = validate_polygons_geojson(
            normalized_geojson,
            width=width,
            height=height,
            check_geometry_consistency=True,
            check_rfc7946=True,
        )
        if errs:
            raise ValueError(f"{sid}: invalid polygons GeoJSON:\n- " + "\n- ".join(errs))

        src_mask = tlm.read_mask(src_label, (0, 1, 2, 255))
        if src_mask.shape != (height, width):
            raise ValueError(f"{sid}: label.png shape {src_mask.shape} != {(height, width)}")
        reraster = rasterize_polygons(normalized_geojson, width=width, height=height)
        if not np.array_equal(src_mask, reraster):
            diff_px = int(np.count_nonzero(src_mask != reraster))
            raise ValueError(f"{sid}: re-rasterized polygons differ from source label.png by {diff_px} px")

        if rfc7946_changed:
            pkg_geojson_text = json.dumps(normalized_geojson, indent=2, ensure_ascii=False) + "\n"
            pkg_geojson_bytes = pkg_geojson_text.encode("utf-8")
        else:
            pkg_geojson_bytes = src_geojson_bytes
            pkg_geojson_text = pkg_geojson_bytes.decode("utf-8")

        _assert_no_sensitive_strings(pkg_geojson_text, f"{sid}/polygons.geojson")

        dest_dir = package_root / sid
        dest_label = dest_dir / "label.png"
        dest_geojson = dest_dir / "polygons.geojson"
        dest_annotation = dest_dir / "annotation.json"

        _atomic_write_bytes(dest_label, src_label_bytes)
        _atomic_write_bytes(dest_geojson, pkg_geojson_bytes)

        pkg_label_sha = pcs.sha256_file(dest_label)
        pkg_geojson_sha = pcs.sha256_file(dest_geojson)

        demo_cat = entry.get("demo_catalog") or meta.get("demo_catalog") or {}
        label_summary = meta.get("label_pixel_summary") or {
            **s25b.summarize_label_mask(src_mask),
            "uncertain_percent": round(s25b.summarize_label_mask(src_mask)["uncertain_ratio"] * 100.0, 4),
        }
        counts = defaultdict(int)
        for feat in normalized_geojson["features"]:
            counts[int(feat["properties"]["class_code"])] += 1
        labeled_counts = meta.get("labeled_counts") or {
            "lost_buildings": int(counts[1]),
            "new_buildings": int(counts[2]),
            "uncertain_regions": int(counts[255]),
            "total_polygons": int(len(normalized_geojson["features"])),
        }

        annotation = {
            "schema_version": 1,
            "source_of_truth": f"data/annotations/naip/{sid}",
            "target_working_dir": f"runs/stage25/labels/{sid}",
            "scene_id": sid,
            "display_name_tr": meta.get("display_name_tr") or entry["display_name_tr"],
            "city": meta.get("city") or entry["city"],
            "state": meta.get("state") or entry["state"],
            "country": meta.get("country") or entry.get("country", "USA"),
            "group": meta.get("group") or entry["group"],
            "scenario_bucket": meta.get("scenario_bucket") or entry["scenario_bucket"],
            "evidence_type": meta.get("evidence_type") or entry["evidence_type"],
            "source": meta.get("source") or entry["source"],
            "license": license_text,
            "license_url": meta.get("license_url") or entry["license_url"],
            "attribution": meta.get("attribution") or entry.get("attribution", ""),
            "t1_date": meta.get("t1_date") or entry["t1_date"],
            "t2_date": meta.get("t2_date") or entry["t2_date"],
            "t1_stac_item_id": meta.get("t1_stac_item_id") or entry.get("t1_stac_item_id", ""),
            "t2_stac_item_id": meta.get("t2_stac_item_id") or entry.get("t2_stac_item_id", ""),
            "crs": meta.get("crs") or entry["crs"],
            "utm_bbox": meta.get("utm_bbox") or entry["utm_bbox"],
            "bbox": meta.get("bbox") or entry["bbox"],
            "target_resolution_m": float(meta.get("target_resolution_m") or entry["target_resolution_m"]),
            "width": width,
            "height": height,
            "classes": dict(PORTABLE_CLASS_MAP),
            "demo_usage": {
                "included_in_demo_catalog": bool(demo_cat.get("included", False)),
                "blind_benchmark_eligible": False,
                "reference_coverage": str(demo_cat.get("reference_coverage", "unknown")),
            },
            "labeling_status": str(meta.get("labeling_status") or "agent_labeled_awaiting_human_review"),
            "labeling_method": str(meta.get("labeling_method") or ""),
            "labeler": str(meta.get("labeler") or ""),
            "qa_auditor": str(meta.get("qa_auditor") or ""),
            "qa_status": str(meta.get("qa_status") or ""),
            "reviewer": str(meta.get("reviewer") or "pending_human_review"),
            "reviewed": bool(meta.get("reviewed", False)),
            "labeled_counts": labeled_counts,
            "label_pixel_summary": label_summary,
            "files": {
                "label": {
                    "path": f"data/annotations/naip/{sid}/label.png",
                    "sha256": pkg_label_sha,
                    "source_sha256": src_label_sha,
                    "pixel_identical_to_source": True,
                },
                "polygons": {
                    "path": f"data/annotations/naip/{sid}/polygons.geojson",
                    "sha256": pkg_geojson_sha,
                    "source_sha256": src_geojson_sha,
                    "rfc7946_normalized": bool(rfc7946_changed),
                },
            },
        }
        if meta.get("qa_notes"):
            annotation["qa_notes"] = str(meta["qa_notes"])
        if annotation["reviewed"] is not False:
            raise ValueError(f"{sid}: refusing to export reviewed=True without verified human sign-off")

        annotation_text = json.dumps(annotation, indent=2, ensure_ascii=False) + "\n"
        _assert_no_sensitive_strings(annotation_text, f"{sid}/annotation.json")
        _atomic_write_text(dest_annotation, annotation_text)

        results[sid] = {
            "status": "exported",
            "rfc7946_normalized": bool(rfc7946_changed),
            "label_sha256": pkg_label_sha,
            "source_label_sha256": src_label_sha,
            "polygons_sha256": pkg_geojson_sha,
            "source_polygons_sha256": src_geojson_sha,
        }

    return results


def verify_annotation_package(
    package_root: Path = DEFAULT_ANNOTATION_PACKAGE_ROOT,
    manifest_path: Path = s25b.DEFAULT_EVAL_MANIFEST,
    scene_ids: list[str] | None = None,
) -> dict[str, dict]:
    """Verify portable annotation package strictly from package_root and manifest (zero runs/ dependency)."""
    package_root = Path(package_root)
    scenes = _select_manifest_scenes(manifest_path, scene_ids)
    verified: dict[str, dict] = {}

    for entry in scenes:
        sid = entry["id"]
        pkg_dir = package_root / sid
        ann_path = pkg_dir / "annotation.json"
        lbl_path = pkg_dir / "label.png"
        geo_path = pkg_dir / "polygons.geojson"
        for req in (ann_path, lbl_path, geo_path):
            if not req.is_file():
                raise FileNotFoundError(f"{sid}: missing package file {req}")

        ann_text = ann_path.read_text(encoding="utf-8")
        geo_text = geo_path.read_text(encoding="utf-8")
        _assert_no_sensitive_strings(ann_text, f"{sid}/annotation.json")
        _assert_no_sensitive_strings(geo_text, f"{sid}/polygons.geojson")

        ann = json.loads(ann_text)
        if ann.get("scene_id") != sid:
            raise ValueError(f"{sid}: annotation.json scene_id mismatch ({ann.get('scene_id')!r})")
        if ann.get("reviewed") is not False:
            raise ValueError(f"{sid}: annotation.json must keep reviewed=False")

        width = int(entry["width"])
        height = int(entry["height"])
        if int(ann.get("width", 0)) != width or int(ann.get("height", 0)) != height:
            raise ValueError(f"{sid}: annotation.json size does not match manifest {(width, height)}")

        files_meta = ann.get("files") or {}
        exp_lbl_sha = str((files_meta.get("label") or {}).get("sha256", "")).lower()
        exp_geo_sha = str((files_meta.get("polygons") or {}).get("sha256", "")).lower()
        got_lbl_sha = pcs.sha256_file(lbl_path)
        got_geo_sha = pcs.sha256_file(geo_path)
        if not exp_lbl_sha or got_lbl_sha != exp_lbl_sha:
            raise ValueError(f"{sid}: package label.png SHA-256 mismatch ({got_lbl_sha} != {exp_lbl_sha})")
        if not exp_geo_sha or got_geo_sha != exp_geo_sha:
            raise ValueError(f"{sid}: package polygons.geojson SHA-256 mismatch ({got_geo_sha} != {exp_geo_sha})")

        gj = json.loads(geo_text)
        errs = validate_polygons_geojson(
            gj, width=width, height=height, check_geometry_consistency=True, check_rfc7946=True
        )
        if errs:
            raise ValueError(f"{sid}: package GeoJSON invalid:\n- " + "\n- ".join(errs))

        mask = tlm.read_mask(lbl_path, (0, 1, 2, 255))
        if mask.shape != (height, width):
            raise ValueError(f"{sid}: package label.png shape {mask.shape} != {(height, width)}")
        reraster = rasterize_polygons(gj, width=width, height=height)
        diff_px = int(np.count_nonzero(mask != reraster))
        if diff_px != 0:
            raise ValueError(f"{sid}: package polygons.geojson rasterizes with {diff_px} differing pixels")

        verified[sid] = {
            "status": "verified",
            "annotation": ann,
            "label_sha256": got_lbl_sha,
            "polygons_sha256": got_geo_sha,
            "rerasterized_pixel_diffs": 0,
            "width": width,
            "height": height,
        }

    return verified


def _is_placeholder_meta_value(key: str, value) -> bool:
    if key in _UNLABELED_PLACEHOLDERS:
        return value in _UNLABELED_PLACEHOLDERS[key]
    return value is None


def _inspect_local_metadata_for_restore(
    dst_meta: Path,
    ann: dict,
) -> tuple[dict | None, list[dict]]:
    """Read and validate existing local metadata.json before any restore writes."""
    if not dst_meta.is_file():
        return None, []
    try:
        raw = json.loads(dst_meta.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, [
            {
                "file": "metadata.json",
                "field": None,
                "reason": "corrupt_json",
                "detail": str(exc),
            }
        ]
    if not isinstance(raw, dict):
        return None, [
            {
                "file": "metadata.json",
                "field": None,
                "reason": "invalid_root_type",
                "detail": f"Expected JSON object, got {type(raw).__name__}",
            }
        ]

    conflicts: list[dict] = []
    if "files" in raw and raw["files"] is not None and not isinstance(raw["files"], dict):
        conflicts.append(
            {
                "file": "metadata.json",
                "field": "files",
                "reason": "invalid_field_type",
                "detail": f"Expected dict for 'files', got {type(raw['files']).__name__}",
            }
        )

    for key, expected_type in _METADATA_FIELD_TYPES.items():
        if key not in raw or raw[key] is None:
            continue
        local_val = raw[key]
        if expected_type is bool:
            if not isinstance(local_val, bool):
                conflicts.append(
                    {
                        "file": "metadata.json",
                        "field": key,
                        "reason": "invalid_field_type",
                        "detail": f"Expected bool for '{key}', got {type(local_val).__name__}",
                    }
                )
                continue
        elif not isinstance(local_val, expected_type):
            conflicts.append(
                {
                    "file": "metadata.json",
                    "field": key,
                    "reason": "invalid_field_type",
                    "detail": f"Expected {expected_type.__name__} for '{key}', got {type(local_val).__name__}",
                }
            )
            continue

        pkg_val = ann.get(key)
        if key == "reviewed":
            if local_val != bool(pkg_val):
                conflicts.append(
                    {
                        "file": "metadata.json",
                        "field": key,
                        "reason": "metadata_conflict",
                        "local_value": local_val,
                        "package_value": bool(pkg_val),
                    }
                )
            continue

        if _is_placeholder_meta_value(key, local_val):
            continue
        if pkg_val is None:
            conflicts.append(
                {
                    "file": "metadata.json",
                    "field": key,
                    "reason": "metadata_conflict",
                    "local_value": local_val,
                    "package_value": None,
                }
            )
        elif local_val != pkg_val:
            conflicts.append(
                {
                    "file": "metadata.json",
                    "field": key,
                    "reason": "metadata_conflict",
                    "local_value": local_val,
                    "package_value": pkg_val,
                }
            )

    local_files = raw.get("files") if isinstance(raw.get("files"), dict) else {}
    for fkey in ("label", "polygons"):
        entry = local_files.get(fkey)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            conflicts.append(
                {
                    "file": "metadata.json",
                    "field": f"files.{fkey}",
                    "reason": "invalid_field_type",
                    "detail": f"Expected dict for 'files.{fkey}', got {type(entry).__name__}",
                }
            )
            continue
        local_sha = entry.get("sha256")
        pkg_sha = (ann.get("files") or {}).get(fkey, {}).get("sha256")
        if local_sha and pkg_sha and str(local_sha).lower() != str(pkg_sha).lower():
            conflicts.append(
                {
                    "file": "metadata.json",
                    "field": f"files.{fkey}.sha256",
                    "reason": "metadata_conflict",
                    "local_value": local_sha,
                    "package_value": pkg_sha,
                }
            )

    return raw, conflicts


def _merge_annotation_into_metadata(entry: dict, ann: dict, existing_meta: dict | None) -> dict:
    """Merge portable annotation metadata into a working metadata.json dict without overwriting local review."""
    sid = entry["id"]
    base = json.loads(json.dumps(existing_meta)) if isinstance(existing_meta, dict) else json.loads(json.dumps(entry))
    for key in (
        "labeling_status",
        "labeling_method",
        "labeler",
        "qa_auditor",
        "qa_status",
        "qa_notes",
        "labeled_counts",
        "label_pixel_summary",
    ):
        if key in ann and ann[key] is not None:
            if key not in base or _is_placeholder_meta_value(key, base.get(key)):
                base[key] = json.loads(json.dumps(ann[key]))
    if "reviewer" not in base or _is_placeholder_meta_value("reviewer", base.get("reviewer")):
        base["reviewer"] = ann.get("reviewer", "pending_human_review")
    if "reviewed" not in base or base.get("reviewed") is None:
        base["reviewed"] = bool(ann.get("reviewed", False))
    rel_dir = f"runs/stage25/labels/{sid}"
    files = base.setdefault("files", {})
    files["label"] = {
        "path": f"{rel_dir}/label.png",
        "sha256": ann["files"]["label"]["sha256"],
    }
    files["polygons"] = {
        "path": f"{rel_dir}/polygons.geojson",
        "sha256": ann["files"]["polygons"]["sha256"],
    }
    return base


def restore_annotations_from_package(
    package_root: Path = DEFAULT_ANNOTATION_PACKAGE_ROOT,
    labels_root: Path = s25b.DEFAULT_LABELS_ROOT,
    manifest_path: Path = s25b.DEFAULT_EVAL_MANIFEST,
    scene_ids: list[str] | None = None,
) -> dict[str, dict]:
    """Safely restore tracked NAIP annotations into runs/stage25/labels/<id>/.

    Single source of truth direction: ``data/annotations/naip/<id>/`` -> ``runs/stage25/labels/<id>/``.
    - Rejects any corrupt package BEFORE writing any file.
    - No-op when local working copy already matches the verified package.
    - Never overwrites diverging local files; reports exact diffs with ``status="conflict"``.
    """
    package_root = Path(package_root)
    labels_root = Path(labels_root)
    scenes = _select_manifest_scenes(manifest_path, scene_ids)
    verified = verify_annotation_package(
        package_root=package_root, manifest_path=manifest_path, scene_ids=scene_ids
    )
    results: dict[str, dict] = {}

    for entry in scenes:
        sid = entry["id"]
        info = verified[sid]
        ann = info["annotation"]
        pkg_dir = package_root / sid
        dst_dir = labels_root / sid

        pkg_label_bytes = (pkg_dir / "label.png").read_bytes()
        pkg_geo_bytes = (pkg_dir / "polygons.geojson").read_bytes()
        dst_label = dst_dir / "label.png"
        dst_geo = dst_dir / "polygons.geojson"
        dst_meta = dst_dir / "metadata.json"

        conflicts: list[dict] = []
        for fname, pkg_bytes, pkg_sha, dst_path in (
            ("label.png", pkg_label_bytes, info["label_sha256"], dst_label),
            ("polygons.geojson", pkg_geo_bytes, info["polygons_sha256"], dst_geo),
        ):
            if dst_path.is_file():
                dst_bytes = dst_path.read_bytes()
                if dst_bytes != pkg_bytes:
                    conflict = {
                        "file": fname,
                        "target_path": str(dst_path),
                        "target_sha256": pcs.sha256_file(dst_path),
                        "package_sha256": pkg_sha,
                    }
                    if fname == "label.png":
                        try:
                            a_mask = tlm.read_mask(dst_path, (0, 1, 2, 255))
                            b_mask = tlm.read_mask(pkg_dir / "label.png", (0, 1, 2, 255))
                            conflict["differing_pixels"] = (
                                int(np.count_nonzero(a_mask != b_mask))
                                if a_mask.shape == b_mask.shape
                                else None
                            )
                        except Exception:
                            conflict["differing_pixels"] = None
                    conflicts.append(conflict)

        existing_meta, meta_conflicts = _inspect_local_metadata_for_restore(dst_meta, ann)
        conflicts.extend(meta_conflicts)

        if conflicts:
            conflict_fields = [
                c["field"] for c in conflicts if c.get("field") is not None
            ]
            results[sid] = {
                "status": "conflict",
                "conflicts": conflicts,
                "conflict_fields": conflict_fields,
                "label_sha256": info["label_sha256"],
                "polygons_sha256": info["polygons_sha256"],
            }
            continue

        wrote_any = False
        if not dst_label.is_file():
            _atomic_write_bytes(dst_label, pkg_label_bytes)
            wrote_any = True
        if not dst_geo.is_file():
            _atomic_write_bytes(dst_geo, pkg_geo_bytes)
            wrote_any = True

        merged_meta = _merge_annotation_into_metadata(entry, ann, existing_meta)
        if existing_meta != merged_meta:
            _atomic_write_text(dst_meta, json.dumps(merged_meta, indent=2, ensure_ascii=False) + "\n")
            wrote_any = True

        dst_mask = tlm.read_mask(dst_label, (0, 1, 2, 255))
        pkg_mask = tlm.read_mask(pkg_dir / "label.png", (0, 1, 2, 255))
        results[sid] = {
            "status": "restored" if wrote_any else "up_to_date",
            "label_sha256": pcs.sha256_file(dst_label),
            "polygons_sha256": pcs.sha256_file(dst_geo),
            "png_byte_identical": dst_label.read_bytes() == pkg_label_bytes,
            "decoded_pixel_identical": bool(np.array_equal(dst_mask, pkg_mask)),
            "rerasterized_pixel_diffs": 0,
        }

    return results
