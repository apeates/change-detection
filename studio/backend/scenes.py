"""Curated five-scene Studio selection, all external scenes, and LEVIR split catalog helpers.

Reuses ``stage25b_loss_eval.load_external_demo_scenes`` (keeping all 16 external scenes
and zero duplicated files) and ``levir_data.DEFAULT_DATA_ROOT``.
The ``levir_test`` split is ONLY scanned or resolved when explicitly requested by group
or exact allowlisted ``test_<n>`` scene ID; default catalog, health, train, val, and
benchmark endpoints never touch the test directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from change_detection.data import levir_data
import stage25b_loss_eval as s25b
from change_detection.inference import tinycd as td


FEATURED_EXTERNAL_SCENES: tuple[tuple[str, str], ...] = (
    ("irvine_great_park_construction", "Yeni yapılaşma, referans yok"),
    ("atlanta_forest_cove_med_loss", "Bina kaybı"),
    ("denver_sun_valley_mixed", "Yapım ve kayıp birlikte"),
    ("richmond_creighton_court_large_loss", "Kentsel dönüşüm"),
    ("norfolk_tidewater_gardens_large_loss", "Yoğun yapı kaybı"),
)
FEATURED_EXTERNAL_SCENE_IDS: tuple[str, ...] = tuple(sid for sid, _ in FEATURED_EXTERNAL_SCENES)
FEATURED_SCENARIO_BY_ID: dict[str, str] = dict(FEATURED_EXTERNAL_SCENES)

LEVIR_SPLIT_ID_RE = re.compile(r"^(train|val|test)_([1-9]\d*)$")
ALLOWED_SCENE_ID_RE = re.compile(r"^[a-z0-9_]+$")

LEVIR_VAL_NOTES_TR: dict[str, str] = {
    "val_56": "Temiz doğrulama örneği",
    "val_39": "Yoğun yapılaşma örneği",
}

LEVIR_SPLIT_GROUPS: dict[str, dict[str, str]] = {
    "levir_train": {
        "split": "train",
        "category_tr": "LEVIR-CD eğitim",
        "purpose_tr": "Model bu görüntülerle eğitildi",
        "default_note_tr": "LEVIR-CD eğitim sahnesi",
        "group_note_tr": "LEVIR-CD eğitim bölümü · Model bu görüntülerle eğitildi.",
        "scope_note_tr": "LEVIR-CD eğitim etiketi (model bu görüntülerle eğitildi; genel başarı ölçütü değildir).",
        "missing_hint_tr": "Yerel LEVIR-CD eğitim görüntüleri (train/A ve train/B) bulunamadı.",
    },
    "levir_val": {
        "split": "val",
        "category_tr": "LEVIR-CD doğrulama",
        "purpose_tr": "Model seçiminde kullanıldı",
        "default_note_tr": "LEVIR-CD doğrulama sahnesi",
        "group_note_tr": "LEVIR-CD doğrulama bölümü · Model seçiminde kullanıldı.",
        "scope_note_tr": "LEVIR-CD resmi doğrulama etiketi (checkpoint seçim bölümü; resmi test skoru değildir).",
        "missing_hint_tr": "Yerel LEVIR-CD doğrulama görüntüleri (val/A ve val/B) bulunamadı.",
    },
    "levir_test": {
        "split": "test",
        "category_tr": "LEVIR-CD test",
        "purpose_tr": "Test sahnesi · Tek görüntü sonucu",
        "default_note_tr": "LEVIR-CD test sahnesi",
        "group_note_tr": "LEVIR-CD test bölümü · Tek görüntü sonucu (genel 128 çiftlik resmi test skoru arşivden sunulur).",
        "scope_note_tr": "LEVIR-CD tek test sahnesi etiketi (resmi 128 çiftlik global test skoru değildir).",
        "missing_hint_tr": "Yerel LEVIR-CD test görüntüleri (test/A ve test/B) bulunamadı.",
    },
}
SPLIT_TO_GROUP: dict[str, str] = {meta["split"]: grp for grp, meta in LEVIR_SPLIT_GROUPS.items()}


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
        "split_purpose_tr": None,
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


def _levir_public_dict(group: str, stem: str, *, has_label: bool, order: int | None = None) -> dict:
    meta = LEVIR_SPLIT_GROUPS[group]
    split = meta["split"]
    note = LEVIR_VAL_NOTES_TR.get(stem, meta["default_note_tr"]) if split == "val" else meta["default_note_tr"]
    item = {
        "id": stem,
        "group": group,
        "display_name_tr": f"LEVIR-CD {stem}",
        "scenario_tr": note,
        "short_note_tr": note,
        "split_purpose_tr": meta["purpose_tr"],
        "city": "Texas",
        "state": "Texas",
        "category_tr": meta["category_tr"],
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
            "source": f"levir_cd_{split}",
            "is_official_benchmark": False,
            "scope_note_tr": meta["scope_note_tr"],
            "warning_tr": None,
        },
    }
    if order is not None:
        item["order"] = order
    return item


def _levir_split_scenes(group: str, config: SceneCatalogConfig) -> tuple[dict, ...]:
    meta = LEVIR_SPLIT_GROUPS[group]
    split = meta["split"]
    root_resolved = config.resolved_levir_root.resolve()
    split_root = (root_resolved / split).resolve()
    if not split_root.is_relative_to(root_resolved):
        return ()
    a_dir = split_root / "A"
    b_dir = split_root / "B"
    l_dir = split_root / "label"
    if not (a_dir.is_dir() and b_dir.is_dir()):
        return ()

    all_names = [f"{split}_{idx}" for idx in range(1, levir_data.OFFICIAL_COUNTS[split] + 1)]
    existing = {
        stem for stem in all_names if (a_dir / f"{stem}.png").is_file() and (b_dir / f"{stem}.png").is_file()
    }
    if split == "val":
        featured_names = [Path(name).stem for name in td.DEMO_SCENES]
        ordered = [stem for stem in featured_names if stem in existing]
        ordered.extend(stem for stem in all_names if stem in existing and stem not in ordered)
    else:
        ordered = [stem for stem in all_names if stem in existing]

    return tuple(
        _levir_public_dict(group, stem, has_label=(l_dir / f"{stem}.png").is_file(), order=idx)
        for idx, stem in enumerate(ordered, start=1)
    )


def list_scenes(group: str = "featured", *, config: SceneCatalogConfig | None = None) -> dict:
    """List Studio scenes for ``featured``, ``external_all``, ``levir_train``, ``levir_val``, or ``levir_test``."""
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
                        "split_purpose_tr": None,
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
            "missing_data": False,
            "setup_hint_tr": None,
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
            "missing_data": len(items) == 0,
            "setup_hint_tr": None if items else "Yerel dış sahne görüntüleri bulunamadı.",
            "note_tr": "Tüm 16 LEVIR dışı NAIP demo örneği (9 proje içi manuel referanslı, 7 etiketsiz).",
            "scenes": items,
        }

    if group in LEVIR_SPLIT_GROUPS:
        meta = LEVIR_SPLIT_GROUPS[group]
        split_items = _levir_split_scenes(group, cfg)
        missing = len(split_items) == 0
        return {
            "group": group,
            "count": len(split_items),
            "missing_data": missing,
            "setup_hint_tr": meta["missing_hint_tr"] if missing else None,
            "split_purpose_tr": meta["purpose_tr"],
            "note_tr": meta["group_note_tr"],
            "scenes": list(split_items),
        }

    raise ValueError(f"Desteklenmeyen sahne grubu: {group!r}")


def resolve_scene_internal(scene_id: str, *, config: SceneCatalogConfig | None = None) -> dict | None:
    """Resolve an allowlisted scene_id to internal file paths and public metadata."""
    if not scene_id or not ALLOWED_SCENE_ID_RE.match(scene_id):
        return None
    cfg = config or SceneCatalogConfig()

    match = LEVIR_SPLIT_ID_RE.match(scene_id)
    if match:
        split = match.group(1)
        idx = int(match.group(2))
        if 1 <= idx <= levir_data.OFFICIAL_COUNTS[split]:
            root_resolved = cfg.resolved_levir_root.resolve()
            split_root = (root_resolved / split).resolve()
            if not split_root.is_relative_to(root_resolved):
                return None
            t1_path = (split_root / "A" / f"{scene_id}.png").resolve()
            t2_path = (split_root / "B" / f"{scene_id}.png").resolve()
            ref_path = (split_root / "label" / f"{scene_id}.png").resolve()
            if not (
                t1_path.is_relative_to(split_root)
                and t2_path.is_relative_to(split_root)
                and ref_path.is_relative_to(split_root)
            ):
                return None
            if not (t1_path.is_file() and t2_path.is_file()):
                return None
            group = SPLIT_TO_GROUP[split]
            meta = LEVIR_SPLIT_GROUPS[group]
            has_label = ref_path.is_file()
            public = _levir_public_dict(group, scene_id, has_label=has_label)
            return {
                "id": scene_id,
                "split": split,
                "sample": f"{scene_id}.png",
                "t1_path": t1_path,
                "t2_path": t2_path,
                "before_title": "Önce (T1)",
                "after_title": "Sonra (T2)",
                "display_title": f"LEVIR-CD {scene_id}",
                "has_reference": has_label,
                "reference_expected": True,
                "reference_path": ref_path if has_label else None,
                "reference_expected_sha256": None,
                "multiclass_reference": False,
                "reference_coverage": "full_frame",
                "reference_reviewed": True,
                "reference_status": "ready" if has_label else "reference_file_missing",
                "reference_warning_tr": None,
                "reference_scope_note_tr": meta["scope_note_tr"],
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
