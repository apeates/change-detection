"""Curated five-scene Studio selection and LEVIR validation catalog helpers.

Reuses ``stage25b_loss_eval.load_external_demo_scenes`` (keeping all 16 external scenes
and zero duplicated files) and ``levir_data.DEFAULT_DATA_ROOT`` (validation split only;
never scans or reads the official LEVIR-CD test directory).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import levir_data
import stage25b_loss_eval as s25b
import tinycd_demo as td


FEATURED_EXTERNAL_SCENES: tuple[tuple[str, str], ...] = (
    ("irvine_great_park_construction", "Yeni yapılaşma, referans yok"),
    ("atlanta_forest_cove_med_loss", "Bina kaybı"),
    ("denver_sun_valley_mixed", "Yapım ve kayıp birlikte"),
    ("richmond_creighton_court_large_loss", "Kentsel dönüşüm"),
    ("norfolk_tidewater_gardens_large_loss", "Yoğun yapı kaybı"),
)
FEATURED_EXTERNAL_SCENE_IDS: tuple[str, ...] = tuple(sid for sid, _ in FEATURED_EXTERNAL_SCENES)
FEATURED_SCENARIO_BY_ID: dict[str, str] = dict(FEATURED_EXTERNAL_SCENES)

LEVIR_VAL_ID_RE = re.compile(r"^val_([1-9]\d*)$")
ALLOWED_SCENE_ID_RE = re.compile(r"^[a-z0-9_]+$")

LEVIR_VAL_NOTES_TR: dict[str, str] = {
    "val_56": "Temiz doğrulama örneği",
    "val_39": "Yoğun yapılaşma örneği",
}


@dataclass(frozen=True)
class SceneCatalogConfig:
    custom_manifest_path: Path = s25b.DEFAULT_CUSTOM_MANIFEST
    custom_root: Path = s25b.DEFAULT_CUSTOM_SCENES_ROOT
    stage25b_manifest_path: Path = s25b.DEFAULT_EVAL_MANIFEST
    labels_root: Path = s25b.DEFAULT_LABELS_ROOT
    annotation_package_root: Path = s25b.DEFAULT_ANNOTATION_PACKAGE_ROOT
    levir_data_root: Path | None = None

    @property
    def resolved_levir_root(self) -> Path:
        return Path(self.levir_data_root) if self.levir_data_root is not None else Path(levir_data.DEFAULT_DATA_ROOT)


def _load_external_by_id(config: SceneCatalogConfig) -> tuple[tuple[dict, ...], dict[str, dict]]:
    all_scenes = s25b.load_external_demo_scenes(
        custom_manifest_path=config.custom_manifest_path,
        custom_root=config.custom_root,
        stage25b_manifest_path=config.stage25b_manifest_path,
        labels_root=config.labels_root,
        annotation_package_root=config.annotation_package_root,
    )
    return all_scenes, {scene["id"]: scene for scene in all_scenes}


def _external_to_public_dict(scene: dict, *, group: str, order: int | None = None) -> dict:
    sid = scene["id"]
    t1_ready = Path(scene["t1_path"]).is_file()
    t2_ready = Path(scene["t2_path"]).is_file()
    images_ready = t1_ready and t2_ready
    ref_expected = bool(scene.get("reference_expected", False))
    ref_status = str(scene.get("reference_status", "none"))
    ref_available = bool(scene.get("has_reference", False)) and ref_status == "ready"
    item = {
        "id": sid,
        "group": group,
        "display_name_tr": scene["display_name_tr"],
        "scenario_tr": FEATURED_SCENARIO_BY_ID.get(sid, scene["short_note_tr"]),
        "short_note_tr": scene["short_note_tr"],
        "city": scene["city"],
        "state": scene["state"],
        "category_tr": scene["category_tr"],
        "t1_date": scene["t1_date"],
        "t2_date": scene["t2_date"],
        "width": int(scene["width"]),
        "height": int(scene["height"]),
        "target_resolution_m": float(scene["target_resolution_m"]),
        "ground_extent_m": list(scene["ground_extent_m"]),
        "provider": scene["provider"],
        "license": scene["license"],
        "license_url": scene["license_url"],
        "ready": images_ready,
        "images": {
            "t1": f"/api/scenes/{sid}/images/t1",
            "t2": f"/api/scenes/{sid}/images/t2",
        },
        "reference": {
            "expected": ref_expected,
            "available": ref_available,
            "status": ref_status,
            "coverage": str(scene.get("reference_coverage", "none")),
            "reviewed": bool(scene.get("reference_reviewed", False)),
            "source": str(scene.get("reference_source", "none")),
            "is_official_benchmark": False,
            "scope_note_tr": str(scene.get("reference_scope_note_tr", "")),
            "warning_tr": scene.get("reference_warning_tr"),
        },
    }
    if order is not None:
        item["order"] = order
    return item


def _levir_val_scenes(config: SceneCatalogConfig) -> tuple[dict, ...]:
    val_root = config.resolved_levir_root / "val"
    a_dir = val_root / "A"
    b_dir = val_root / "B"
    l_dir = val_root / "label"
    if not (a_dir.is_dir() and b_dir.is_dir()):
        return ()

    featured_names = [Path(name).stem for name in td.DEMO_SCENES]
    all_names = [f"val_{idx}" for idx in range(1, levir_data.OFFICIAL_COUNTS["val"] + 1)]
    existing = {
        stem for stem in all_names if (a_dir / f"{stem}.png").is_file() and (b_dir / f"{stem}.png").is_file()
    }
    ordered = [stem for stem in featured_names if stem in existing]
    ordered.extend(stem for stem in all_names if stem in existing and stem not in ordered)

    items = []
    for idx, stem in enumerate(ordered, start=1):
        has_label = (l_dir / f"{stem}.png").is_file()
        items.append(
            {
                "id": stem,
                "group": "levir_val",
                "order": idx,
                "display_name_tr": f"LEVIR-CD {stem}",
                "scenario_tr": LEVIR_VAL_NOTES_TR.get(stem, "LEVIR-CD doğrulama sahnesi"),
                "short_note_tr": LEVIR_VAL_NOTES_TR.get(stem, "LEVIR-CD doğrulama sahnesi"),
                "city": "Texas",
                "state": "Texas",
                "category_tr": "LEVIR-CD doğrulama",
                "t1_date": None,
                "t2_date": None,
                "width": td.SCENE_SIZE,
                "height": td.SCENE_SIZE,
                "target_resolution_m": 0.5,
                "ground_extent_m": [512.0, 512.0],
                "provider": "LEVIR-CD (Beihang University)",
                "license": "Academic research dataset",
                "license_url": "https://justchenhao.github.io/LEVIR/",
                "ready": True,
                "images": {
                    "t1": f"/api/scenes/{stem}/images/t1",
                    "t2": f"/api/scenes/{stem}/images/t2",
                },
                "reference": {
                    "expected": True,
                    "available": has_label,
                    "status": "ready" if has_label else "reference_file_missing",
                    "coverage": "full_frame",
                    "reviewed": True,
                    "source": "levir_cd_val",
                    "is_official_benchmark": False,
                    "scope_note_tr": "LEVIR-CD resmi doğrulama etiketi (checkpoint seçim bölümü; resmi test skoru değildir).",
                    "warning_tr": None,
                },
            }
        )
    return tuple(items)


def list_scenes(group: str = "featured", *, config: SceneCatalogConfig | None = None) -> dict:
    """List Studio scenes for ``featured`` (5 external scenes), ``levir_val``, or ``external_all``."""
    cfg = config or SceneCatalogConfig()
    if group == "featured":
        all_scenes, by_id = _load_external_by_id(cfg)
        selected = []
        for idx, (sid, scenario_tr) in enumerate(FEATURED_EXTERNAL_SCENES, start=1):
            scene = by_id.get(sid)
            if scene is None:
                selected.append(
                    {
                        "id": sid,
                        "group": "featured",
                        "order": idx,
                        "display_name_tr": sid,
                        "scenario_tr": scenario_tr,
                        "ready": False,
                        "images": {
                            "t1": f"/api/scenes/{sid}/images/t1",
                            "t2": f"/api/scenes/{sid}/images/t2",
                        },
                        "reference": {
                            "expected": False,
                            "available": False,
                            "status": "scene_missing_from_catalog",
                            "coverage": "none",
                            "reviewed": False,
                            "source": "none",
                            "is_official_benchmark": False,
                            "scope_note_tr": "Sahne katalogda bulunamadı.",
                            "warning_tr": "Sahne katalogda bulunamadı; başka sahneye geçilmedi.",
                        },
                    }
                )
            else:
                selected.append(_external_to_public_dict(scene, group="featured", order=idx))
        return {
            "group": "featured",
            "count": len(selected),
            "source_external_count": len(all_scenes),
            "note_tr": (
                "Ana seçkideki 5 sahne (4 proje içi manuel referanslı, 1 etiketsiz) "
                "görsel inceleme ve demo içindir; bağımsız başarı ölçümü değildir."
            ),
            "scenes": selected,
        }

    if group == "external_all":
        all_scenes, _ = _load_external_by_id(cfg)
        items = [
            _external_to_public_dict(scene, group="external_all", order=idx)
            for idx, scene in enumerate(all_scenes, start=1)
        ]
        return {
            "group": "external_all",
            "count": len(items),
            "source_external_count": len(all_scenes),
            "note_tr": "Tüm 16 LEVIR dışı NAIP demo örneği (9 proje içi manuel referanslı, 7 etiketsiz).",
            "scenes": items,
        }

    if group == "levir_val":
        val_items = _levir_val_scenes(cfg)
        return {
            "group": "levir_val",
            "count": len(val_items),
            "note_tr": "LEVIR-CD doğrulama bölümü (resmi test dizini bu API üzerinden okunmaz).",
            "scenes": list(val_items),
        }

    raise ValueError(f"Desteklenmeyen sahne grubu: {group!r}")


def resolve_scene_internal(scene_id: str, *, config: SceneCatalogConfig | None = None) -> dict | None:
    """Resolve an allowed scene_id to internal file paths and public metadata (never accepts LEVIR test)."""
    if not scene_id or not ALLOWED_SCENE_ID_RE.match(scene_id):
        return None
    cfg = config or SceneCatalogConfig()

    # Check LEVIR validation scene first
    match = LEVIR_VAL_ID_RE.match(scene_id)
    if match:
        idx = int(match.group(1))
        if 1 <= idx <= levir_data.OFFICIAL_COUNTS["val"]:
            val_root = cfg.resolved_levir_root / "val"
            t1_path = val_root / "A" / f"{scene_id}.png"
            t2_path = val_root / "B" / f"{scene_id}.png"
            ref_path = val_root / "label" / f"{scene_id}.png"
            if not (t1_path.is_file() and t2_path.is_file()):
                return None
            public = next((s for s in _levir_val_scenes(cfg) if s["id"] == scene_id), None)
            return {
                "id": scene_id,
                "split": "val",
                "sample": f"{scene_id}.png",
                "t1_path": t1_path,
                "t2_path": t2_path,
                "before_title": "Önce (T1)",
                "after_title": "Sonra (T2)",
                "display_title": f"LEVIR-CD {scene_id}",
                "has_reference": ref_path.is_file(),
                "reference_expected": True,
                "reference_path": ref_path if ref_path.is_file() else None,
                "reference_expected_sha256": None,
                "multiclass_reference": False,
                "reference_coverage": "full_frame",
                "reference_reviewed": True,
                "reference_status": "ready" if ref_path.is_file() else "reference_file_missing",
                "reference_warning_tr": None,
                "reference_scope_note_tr": "LEVIR-CD resmi doğrulama etiketi (resmi test skoru değildir).",
                "public": public,
            }
        return None

    # External NAIP scene (all 16 external scenes are addressable by exact ID; featured is the 5-scene subset)
    _, by_id = _load_external_by_id(cfg)
    scene = by_id.get(scene_id)
    if scene is None:
        return None
    group = "featured" if scene_id in FEATURED_SCENARIO_BY_ID else "external_all"
    public = _external_to_public_dict(scene, group=group)
    return {
        "id": scene_id,
        "split": "custom",
        "sample": scene_id,
        "t1_path": Path(scene["t1_path"]),
        "t2_path": Path(scene["t2_path"]),
        "before_title": f"Önce ({scene['t1_date']})",
        "after_title": f"Sonra ({scene['t2_date']})",
        "display_title": scene["display_name_tr"],
        "has_reference": bool(scene.get("reference_expected", False)),
        "reference_expected": bool(scene.get("reference_expected", False)),
        "reference_path": scene.get("reference_path"),
        "reference_expected_sha256": scene.get("reference_expected_sha256"),
        "multiclass_reference": bool(scene.get("reference_expected", False)),
        "reference_coverage": str(scene.get("reference_coverage", "none")),
        "reference_reviewed": bool(scene.get("reference_reviewed", False)),
        "reference_status": str(scene.get("reference_status", "none")),
        "reference_warning_tr": scene.get("reference_warning_tr"),
        "reference_scope_note_tr": str(scene.get("reference_scope_note_tr", "")),
        "public": public,
    }
