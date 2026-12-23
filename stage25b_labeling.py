"""Stage 2.5B-2 pixel-level roof polygon GeoJSON, lossless mask rasterization,
6-panel visual review packs, metadata finalization, and offline HTML gallery.

Strictly compatible with ``tinycd_loss_masks.py`` and ``stage25b_loss_eval.py``.
Never runs any change-detection model, never marks ``reviewed=true``, and never
creates ``freeze.json``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import html
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw
from rasterio.crs import CRS
from rasterio.warp import transform as rio_transform

from change_detection.scenes import prepare_custom_scenes as pcs
from change_detection.scenes import stage25b_loss_eval as s25b
from change_detection.scenes import tinycd_loss_masks as tlm


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_REVIEW_ROOT = REPO_ROOT / "runs" / "stage25" / "review"
DEFAULT_ANNOTATION_PACKAGE_ROOT = REPO_ROOT / "data" / "annotations" / "naip"

PORTABLE_CLASS_MAP = {
    "0": "unchanged_or_non_target",
    "1": "lost_building",
    "2": "new_building",
    "255": "uncertain_excluded",
}
_LOCAL_PATH_RE = re.compile(r"(/Users/|/home/|[A-Za-z]:\\)")
_SENSITIVE_QUERY_RE = re.compile(r"[?&](?:sig|se|sp|sv|sr|token|api_key)=", re.IGNORECASE)

CLASS_NAMES = {
    1: "lost_building",
    2: "new_building",
    255: "uncertain",
}

MASK_PALETTE = {
    0: (30, 36, 44),      # slate background / unchanged
    1: (239, 68, 68),     # crimson: lost building (T1 -> absent in T2)
    2: (6, 182, 212),     # cyan: new building (absent in T1 -> T2)
    255: (245, 158, 11),  # amber: uncertain / occluded
}


def pixel_ring_to_wgs84(
    ring: list[list[float]],
    crs_code: str,
    utm_bbox: list[float],
    resolution_m: float,
) -> list[list[float]]:
    """Project a closed pixel-space [[x, y], ...] ring into RFC 7946 WGS84 [lon, lat]."""
    minx, _miny, _maxx, maxy = (float(v) for v in utm_bbox)
    xs = [minx + float(pt[0]) * float(resolution_m) for pt in ring]
    ys = [maxy - float(pt[1]) * float(resolution_m) for pt in ring]
    lons, lats = rio_transform(CRS.from_string(crs_code), CRS.from_epsg(4326), xs, ys)
    return [[round(float(lon), 7), round(float(lat), 7)] for lon, lat in zip(lons, lats, strict=True)]


def wgs84_ring_to_pixel(
    ring: list[list[float]],
    crs_code: str,
    utm_bbox: list[float],
    resolution_m: float,
) -> list[list[float]]:
    """Convert a WGS84 [lon, lat] ring back into pixel-space [x, y] coordinates."""
    minx, _miny, _maxx, maxy = (float(v) for v in utm_bbox)
    lons = [float(pt[0]) for pt in ring]
    lats = [float(pt[1]) for pt in ring]
    xs, ys = rio_transform(CRS.from_epsg(4326), CRS.from_string(crs_code), lons, lats)
    return [
        [round((float(x) - minx) / float(resolution_m), 2), round((maxy - float(y)) / float(resolution_m), 2)]
        for x, y in zip(xs, ys, strict=True)
    ]


def ensure_closed_ring(ring: list[list[float]]) -> list[list[float]]:
    """Return a clean float ring with first point repeated at the end."""
    pts = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in ring]
    if len(pts) >= 3 and pts[0] != pts[-1]:
        pts.append(list(pts[0]))
    return pts


def ring_signed_area(ring: list[list[float]]) -> float:
    """Return signed shoelace area of a closed 2D ring (>0 CCW, <0 CW in right-handed XY/WGS84)."""
    if len(ring) < 4:
        return 0.0
    area = 0.0
    for idx in range(len(ring) - 1):
        x0, y0 = float(ring[idx][0]), float(ring[idx][1])
        x1, y1 = float(ring[idx + 1][0]), float(ring[idx + 1][1])
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def enforce_rfc7946_ring(ring: list[list[float]], *, is_outer: bool) -> list[list[float]]:
    """Normalize one closed WGS84 ring to RFC 7946 §3.1.6 (outer CCW > 0, holes CW < 0)."""
    pts = [[float(p[0]), float(p[1])] for p in ring]
    if len(pts) >= 3 and pts[0] != pts[-1]:
        pts.append(list(pts[0]))
    area = ring_signed_area(pts)
    if (is_outer and area < 0.0) or ((not is_outer) and area > 0.0):
        pts = list(reversed(pts))
    return pts


def enforce_rfc7946_winding(wgs_rings: list[list[list[float]]]) -> list[list[list[float]]]:
    """Normalize a polygon's [outer, *holes] WGS84 rings to RFC 7946 §3.1.6 winding."""
    return [
        enforce_rfc7946_ring(ring, is_outer=(idx == 0))
        for idx, ring in enumerate(wgs_rings)
    ]


def normalize_geojson_rfc7946(geojson: dict) -> tuple[dict, bool]:
    """Return a deep copy of FeatureCollection with RFC 7946 WGS84 ring winding and a changed flag."""
    out = copy.deepcopy(geojson)
    changed = False
    for feat in out.get("features", ()):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Polygon":
            continue
        coords = geom.get("coordinates") or []
        normalized = enforce_rfc7946_winding(coords)
        if normalized != coords:
            geom["coordinates"] = normalized
            changed = True
    return out, changed


def ring_equivalence_error(ring_a: list[list[float]], ring_b: list[list[float]]) -> float:
    """Return min L_inf vertex error between two closed rings modulo start rotation and reversal."""
    a = ensure_closed_ring(ring_a)[:-1]
    b = ensure_closed_ring(ring_b)[:-1]
    if len(a) != len(b) or not a:
        return float("inf")
    n = len(a)
    best = float("inf")
    for seq in (b, list(reversed(b))):
        for shift in range(n):
            err = max(
                max(abs(a[i][0] - seq[(i + shift) % n][0]), abs(a[i][1] - seq[(i + shift) % n][1]))
                for i in range(n)
            )
            if err < best:
                best = err
    return float(best)


def check_geometry_pixel_ring_consistency(
    geojson: dict,
    *,
    tolerance_px: float = 0.15,
) -> list[str]:
    """Verify WGS84 geometry and properties.pixel_rings describe the same polygon rings."""
    errors: list[str] = []
    fc_props = geojson.get("properties") or {}
    crs_code = fc_props.get("crs")
    utm_bbox = fc_props.get("utm_bbox")
    res = fc_props.get("target_resolution_m")
    if not (crs_code and utm_bbox and res):
        return ["FeatureCollection properties missing crs, utm_bbox, or target_resolution_m"]

    for idx, feat in enumerate(geojson.get("features", ())):
        props = feat.get("properties") or {}
        bid = str(props.get("building_id") or f"features[{idx}]")
        pixel_rings = props.get("pixel_rings")
        geom = feat.get("geometry") or {}
        if not pixel_rings or geom.get("type") != "Polygon":
            continue
        wgs_rings = geom.get("coordinates") or []
        if len(wgs_rings) != len(pixel_rings):
            errors.append(
                f"{bid}: geometry ring count ({len(wgs_rings)}) != pixel_rings count ({len(pixel_rings)})"
            )
            continue
        for r_idx, (px_ring, wgs_ring) in enumerate(zip(pixel_rings, wgs_rings, strict=True)):
            projected = wgs84_ring_to_pixel(wgs_ring, crs_code, utm_bbox, float(res))
            err = ring_equivalence_error(px_ring, projected)
            if err > float(tolerance_px):
                errors.append(
                    f"{bid}: ring[{r_idx}] geometry vs pixel_rings mismatch ({err:.3f} px > {tolerance_px} px)"
                )
    return errors


def build_polygons_geojson(
    scene_meta: dict,
    features_spec: list[dict],
) -> dict:
    """Build an editable RFC 7946 GeoJSON FeatureCollection with exact pixel_rings.

    Each item in ``features_spec`` expects:
      - ``building_id`` (unique str, e.g. ``L01``, ``N01``, ``U01``)
      - ``class_code`` (int in ``{1, 2, 255}``)
      - ``rings`` (list of polygon rings in pixel coords: ``[outer_ring, *hole_rings]``)
      - ``note`` (optional factual observation string)
    """
    crs_code = scene_meta["crs"]
    utm_bbox = scene_meta["utm_bbox"]
    res = float(scene_meta["target_resolution_m"])
    width = int(scene_meta["width"])
    height = int(scene_meta["height"])

    features = []
    for item in features_spec:
        bid = str(item["building_id"]).strip()
        code = int(item["class_code"])
        if code not in CLASS_NAMES:
            raise ValueError(f"{bid}: invalid class_code {code}; expected one of {sorted(CLASS_NAMES)}")
        raw_rings = item.get("rings")
        if not raw_rings:
            raise ValueError(f"{bid}: missing non-empty 'rings'")
        # Accept either a single ring [[x, y], ...] or list of rings [[[x, y], ...], ...]
        if isinstance(raw_rings[0][0], (int, float)):
            pixel_rings = [ensure_closed_ring(raw_rings)]
        else:
            pixel_rings = [ensure_closed_ring(r) for r in raw_rings]

        wgs_rings = enforce_rfc7946_winding(
            [pixel_ring_to_wgs84(r, crs_code, utm_bbox, res) for r in pixel_rings]
        )
        props = {
            "building_id": bid,
            "class_code": code,
            "label_name": CLASS_NAMES[code],
            "note": str(item.get("note", "")).strip(),
            "pixel_rings": pixel_rings,
        }
        features.append(
            {
                "type": "Feature",
                "id": bid,
                "properties": props,
                "geometry": {"type": "Polygon", "coordinates": wgs_rings},
            }
        )

    fc = {
        "type": "FeatureCollection",
        "properties": {
            "scene_id": scene_meta["id"],
            "crs": crs_code,
            "utm_bbox": utm_bbox,
            "target_resolution_m": res,
            "width": width,
            "height": height,
            "pixel_space_note": "properties.pixel_rings holds exact [x, y] image-pixel coordinates used for lossless mask rasterization; geometry holds RFC 7946 WGS84 coordinates.",
        },
        "features": features,
    }
    errors = validate_polygons_geojson(
        fc, width=width, height=height, check_geometry_consistency=True, check_rfc7946=True
    )
    if errors:
        raise ValueError("Invalid polygons GeoJSON:\n- " + "\n- ".join(errors))
    return fc


def _extract_pixel_rings(feature: dict, fc_props: dict | None = None) -> list[list[list[float]]]:
    props = feature.get("properties") or {}
    pixel_rings = props.get("pixel_rings")
    if pixel_rings:
        return [ensure_closed_ring(r) for r in pixel_rings]
    geom = feature.get("geometry") or {}
    if geom.get("type") == "Polygon" and fc_props and fc_props.get("crs") and fc_props.get("utm_bbox"):
        return [
            ensure_closed_ring(
                wgs84_ring_to_pixel(
                    ring,
                    fc_props["crs"],
                    fc_props["utm_bbox"],
                    float(fc_props["target_resolution_m"]),
                )
            )
            for ring in geom.get("coordinates", [])
        ]
    raise ValueError(f"Feature {props.get('building_id')}: missing pixel_rings and georeferencing")


def _rasterize_feature_rings(rings: list[list[list[float]]], width: int, height: int) -> np.ndarray:
    """Rasterize one polygon (outer ring + optional courtyard holes) to boolean (H, W) mask."""
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    outer = [(float(x), float(y)) for x, y in rings[0]]
    draw.polygon(outer, fill=1)
    for hole in rings[1:]:
        hole_pts = [(float(x), float(y)) for x, y in hole]
        draw.polygon(hole_pts, fill=0)
    return np.asarray(canvas, dtype=np.uint8) > 0


def validate_polygons_geojson(
    geojson: dict,
    width: int,
    height: int,
    *,
    check_geometry_consistency: bool = True,
    check_rfc7946: bool = False,
    geometry_tolerance_px: float = 0.15,
) -> list[str]:
    """Validate GeoJSON polygon rules; return list of error strings (empty when valid)."""
    errors: list[str] = []
    if not isinstance(geojson, dict) or geojson.get("type") != "FeatureCollection":
        return ["GeoJSON root must be a FeatureCollection"]
    features = geojson.get("features")
    if not isinstance(features, list):
        return ["GeoJSON 'features' must be a list"]

    fc_props = geojson.get("properties") or {}
    seen_ids: set[str] = set()
    lost_union = np.zeros((height, width), dtype=bool)
    new_union = np.zeros((height, width), dtype=bool)
    uncertain_union = np.zeros((height, width), dtype=bool)

    for idx, feat in enumerate(features):
        if not isinstance(feat, dict) or feat.get("type") != "Feature":
            errors.append(f"features[{idx}]: must be a GeoJSON Feature")
            continue
        props = feat.get("properties") or {}
        bid = str(props.get("building_id", "")).strip()
        if not bid:
            errors.append(f"features[{idx}]: missing non-empty building_id")
            continue
        if bid in seen_ids:
            errors.append(f"{bid}: duplicate building_id")
        seen_ids.add(bid)

        code = props.get("class_code")
        if code not in CLASS_NAMES:
            errors.append(f"{bid}: invalid class_code {code!r}; expected 1, 2, or 255")
            continue

        try:
            rings = _extract_pixel_rings(feat, fc_props)
        except Exception as exc:
            errors.append(f"{bid}: {exc}")
            continue

        if not rings:
            errors.append(f"{bid}: empty polygon rings")
            continue

        ring_ok = True
        for r_idx, ring in enumerate(rings):
            if len(ring) < 4:
                errors.append(f"{bid}: ring[{r_idx}] must have >= 4 vertices (closed polygon)")
                ring_ok = False
                continue
            if ring[0] != ring[-1]:
                errors.append(f"{bid}: ring[{r_idx}] is not closed")
                ring_ok = False
            unique_pts = {(p[0], p[1]) for p in ring[:-1]}
            if len(unique_pts) < 3:
                errors.append(f"{bid}: ring[{r_idx}] has fewer than 3 distinct vertices")
                ring_ok = False
            for x, y in ring:
                if x < 0.0 or x > float(width) or y < 0.0 or y > float(height):
                    errors.append(f"{bid}: vertex ({x}, {y}) outside [0, {width}] x [0, {height}]")
                    ring_ok = False
                    break

        if not ring_ok:
            continue

        fmask = _rasterize_feature_rings(rings, width, height)
        if not fmask.any():
            errors.append(f"{bid}: rasterizes to 0 pixels")
            continue

        if code == 1:
            lost_union |= fmask
        elif code == 2:
            new_union |= fmask
        elif code == 255:
            uncertain_union |= fmask

    unmasked_conflict = lost_union & new_union & ~uncertain_union
    if unmasked_conflict.any():
        errors.append(
            f"Unresolved class 1 / class 2 overlap ({int(unmasked_conflict.sum())} px) not covered by class 255"
        )

    if check_rfc7946:
        for idx, feat in enumerate(features):
            props = (feat.get("properties") or {}) if isinstance(feat, dict) else {}
            bid = str(props.get("building_id") or f"features[{idx}]")
            geom = (feat.get("geometry") or {}) if isinstance(feat, dict) else {}
            if geom.get("type") != "Polygon":
                continue
            for r_idx, wgs_ring in enumerate(geom.get("coordinates") or ()):
                area = ring_signed_area(wgs_ring)
                if r_idx == 0 and area <= 0.0:
                    errors.append(f"{bid}: outer WGS84 ring must be counter-clockwise (RFC 7946 §3.1.6)")
                elif r_idx > 0 and area >= 0.0:
                    errors.append(f"{bid}: hole ring[{r_idx}] must be clockwise (RFC 7946 §3.1.6)")

    if check_geometry_consistency and not errors:
        errors.extend(check_geometry_pixel_ring_consistency(geojson, tolerance_px=geometry_tolerance_px))

    return errors


def rasterize_polygons(geojson: dict, width: int, height: int) -> np.ndarray:
    """Rasterize validated GeoJSON FeatureCollection to uint8 (H, W) mask with codes {0,1,2,255}.

    Drawing order: class 1 (lost) and class 2 (new) first, then class 255 (uncertain) on top.
    """
    errors = validate_polygons_geojson(geojson, width=width, height=height)
    if errors:
        raise ValueError("Cannot rasterize invalid GeoJSON:\n- " + "\n- ".join(errors))

    fc_props = geojson.get("properties") or {}
    mask = np.zeros((height, width), dtype=np.uint8)
    for target_code in (1, 2, 255):
        for feat in geojson["features"]:
            if int(feat["properties"]["class_code"]) != target_code:
                continue
            rings = _extract_pixel_rings(feat, fc_props)
            fmask = _rasterize_feature_rings(rings, width, height)
            mask[fmask] = np.uint8(target_code)
    return mask


def _draw_polygon_overlay(
    base_rgb: Image.Image,
    geojson: dict,
    include_codes: tuple[int, ...],
    title: str,
) -> Image.Image:
    """Draw semi-transparent fills, crisp outlines, and building_id badges onto an RGB copy."""
    w, h = base_rgb.size
    fc_props = geojson.get("properties") or {}
    rgba = base_rgb.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    fill_alpha = {1: (239, 68, 68, 78), 2: (6, 182, 212, 78), 255: (245, 158, 11, 88)}
    stroke_rgba = {1: (255, 85, 85, 245), 2: (34, 235, 255, 245), 255: (255, 196, 36, 245)}

    badges: list[tuple[int, int, str, tuple[int, int, int]]] = []
    for feat in geojson["features"]:
        code = int(feat["properties"]["class_code"])
        if code not in include_codes:
            continue
        bid = str(feat["properties"]["building_id"])
        rings = _extract_pixel_rings(feat, fc_props)
        fmask = _rasterize_feature_rings(rings, w, h)
        # Apply alpha tint via numpy mask so polygon holes stay completely clear!
        ov_arr = np.asarray(overlay, dtype=np.uint8).copy()
        ov_arr[fmask] = fill_alpha[code]
        overlay = Image.fromarray(ov_arr, mode="RGBA")
        odraw = ImageDraw.Draw(overlay)
        for ring in rings:
            pts = [(float(x), float(y)) for x, y in ring]
            odraw.line(pts, fill=stroke_rgba[code], width=2)
        ys, xs = np.nonzero(fmask)
        if len(xs):
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            badges.append((cx, cy, bid, MASK_PALETTE[code]))

    composed = Image.alpha_composite(rgba, overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)
    for cx, cy, bid, col in badges:
        bw = max(24, len(bid) * 7 + 6)
        bx = max(2, min(w - bw - 2, cx - bw // 2))
        by = max(22, min(h - 15, cy - 6))
        draw.rectangle((bx, by, bx + bw, by + 13), fill=(12, 15, 20), outline=col, width=1)
        draw.text((bx + 3, by + 1), bid, fill=(248, 250, 252))

    # Top label bar (overlay inside top 20px banner so image stays exact WxH? No: add 24px header above)
    out = Image.new("RGB", (w, h + 24), (18, 22, 28))
    out.paste(composed, (0, 24))
    hdr_draw = ImageDraw.Draw(out)
    hdr_draw.text((8, 6), title, fill=(238, 242, 246))
    return out


def _render_color_mask(mask: np.ndarray, geojson: dict, scene_id: str) -> Image.Image:
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for code, color in MASK_PALETTE.items():
        rgb[mask == code] = color
    summary = s25b.summarize_label_mask(mask)
    counts = defaultdict(int)
    for feat in geojson["features"]:
        counts[int(feat["properties"]["class_code"])] += 1

    header_h = 44
    out = Image.new("RGB", (w, h + header_h), (18, 22, 28))
    out.paste(Image.fromarray(rgb, mode="RGB"), (0, header_h))
    draw = ImageDraw.Draw(out)
    cp = summary["class_pixels"]
    unc_pct = summary["uncertain_ratio"] * 100.0
    line1 = f"{scene_id} | Lost(1): {counts[1]} ({cp['1']:,} px) | New(2): {counts[2]} ({cp['2']:,} px) | Uncertain(255): {counts[255]} ({cp['255']:,} px, {unc_pct:.2f}%)"
    draw.text((8, 6), line1, fill=(240, 244, 248))
    legend_items = [
        (0, "0: Sabit/Hedef disi"),
        (1, "1: Kaybolan bina"),
        (2, "2: Yeni bina"),
        (255, "255: Belirsiz"),
    ]
    lx = 8
    for code, text in legend_items:
        draw.rectangle((lx, 24, lx + 12, 36), fill=MASK_PALETTE[code], outline=(220, 225, 230))
        draw.text((lx + 16, 24), text, fill=(215, 222, 230))
        lx += 165
    return out


def _render_zoom_crops(
    t1_rgb: Image.Image,
    t2_rgb: Image.Image,
    geojson: dict,
    scene_id: str,
) -> Image.Image:
    """Render 3x zoomed [T1 | T2 | Polygon Overlay] verification strips for every polygon."""
    w, h = t1_rgb.size
    fc_props = geojson.get("properties") or {}
    a_np = np.asarray(t1_rgb, dtype=np.uint8)
    b_np = np.asarray(t2_rgb, dtype=np.uint8)

    # Pre-render full-scene crisp polygon outlines on T1 (for code 1/255) and T2 (for code 2)
    t1_ov = np.asarray(_draw_polygon_overlay(t1_rgb, geojson, (1, 255), "").crop((0, 24, w, h + 24)))
    t2_ov = np.asarray(_draw_polygon_overlay(t2_rgb, geojson, (2, 255), "").crop((0, 24, w, h + 24)))

    entries = []
    for feat in geojson["features"]:
        bid = str(feat["properties"]["building_id"])
        code = int(feat["properties"]["class_code"])
        rings = _extract_pixel_rings(feat, fc_props)
        fmask = _rasterize_feature_rings(rings, w, h)
        ys, xs = np.nonzero(fmask)
        if not len(xs):
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        entries.append((bid, code, int(fmask.sum()), x0, y0, x1, y1))

    if not entries:
        empty = Image.new("RGB", (600, 120), (20, 24, 30))
        ImageDraw.Draw(empty).text((12, 48), f"{scene_id}: no polygons", fill=(230, 235, 240))
        return empty

    # Group spatially close polygons only if there are > 18 individual polygons (e.g. Norfolk),
    # keeping up to 18 tiles so the contact sheet stays sharp and readable.
    tile_sz = 144  # 3x of 48px or scaled cleanly
    row_w = tile_sz * 3 + 16
    cols = 2 if len(entries) > 6 else 1
    rows_n = int(np.ceil(len(entries) / cols))
    header_h = 30
    cell_h = tile_sz + 22
    canvas = Image.new("RGB", (cols * row_w + (cols + 1) * 10, header_h + rows_n * cell_h + 10), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (10, 8),
        f"{scene_id} | Yakinlastirilmis cati poligon kontrolu ({len(entries)} oge): [T1]  [T2]  [Poligon]",
        fill=(240, 244, 248),
    )

    for idx, (bid, code, area_px, x0, y0, x1, y1) in enumerate(entries):
        col_i = idx % cols
        row_i = idx // cols
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        span = max(x1 - x0 + 1, y1 - y0 + 1)
        half = max(24, min(110, int(span * 0.72)))
        rx0 = max(0, min(w - half * 2, cx - half))
        ry0 = max(0, min(h - half * 2, cy - half))
        rx1 = min(w, rx0 + half * 2)
        ry1 = min(h, ry0 + half * 2)

        crop_t1 = Image.fromarray(a_np[ry0:ry1, rx0:rx1]).resize((tile_sz, tile_sz), Image.NEAREST)
        crop_t2 = Image.fromarray(b_np[ry0:ry1, rx0:rx1]).resize((tile_sz, tile_sz), Image.NEAREST)
        ov_src = t2_ov if code == 2 else t1_ov
        crop_ov = Image.fromarray(ov_src[ry0:ry1, rx0:rx1]).resize((tile_sz, tile_sz), Image.NEAREST)

        ox = 10 + col_i * (row_w + 10)
        oy = header_h + row_i * cell_h
        tag_color = MASK_PALETTE[code]
        draw.text(
            (ox, oy + 2),
            f"{bid} (sinif {code}, {area_px} px, kutu [{x0},{y0}]-[{x1},{y1}])",
            fill=tag_color,
        )
        canvas.paste(crop_t1, (ox, oy + 16))
        canvas.paste(crop_t2, (ox + tile_sz + 4, oy + 16))
        canvas.paste(crop_ov, (ox + tile_sz * 2 + 8, oy + 16))

    return canvas


def render_scene_review_pack(
    scene_dir: Path,
    review_dir: Path,
    geojson: dict | None = None,
) -> dict[str, Path]:
    """Generate all 6 required numbered inspection visuals under ``review_dir``."""
    scene_dir = Path(scene_dir)
    review_dir = Path(review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
    sid = meta["id"]
    if geojson is None:
        geojson = json.loads((scene_dir / "polygons.geojson").read_text(encoding="utf-8"))

    t1_rgb = Image.open(scene_dir / "t1.png").convert("RGB")
    t2_rgb = Image.open(scene_dir / "t2.png").convert("RGB")
    mask = tlm.read_mask(scene_dir / "label.png", (0, 1, 2, 255))

    p1 = review_dir / "01_t1_rgb.png"
    p2 = review_dir / "02_t2_rgb.png"
    p3 = review_dir / "03_t1_lost_polygons.png"
    p4 = review_dir / "04_t2_new_polygons.png"
    p5 = review_dir / "05_color_reference_mask.png"
    p6 = review_dir / "06_zoom_crops.png"

    t1_rgb.save(p1, format="PNG", compress_level=6)
    t2_rgb.save(p2, format="PNG", compress_level=6)
    _draw_polygon_overlay(
        t1_rgb,
        geojson,
        include_codes=(1, 255),
        title=f"{sid} | 03: T1 ({meta['t1_date']}) uzerinde kaybolan binalar (1) ve belirsiz (255)",
    ).save(p3, format="PNG", compress_level=6)
    _draw_polygon_overlay(
        t2_rgb,
        geojson,
        include_codes=(2, 255),
        title=f"{sid} | 04: T2 ({meta['t2_date']}) uzerinde yeni binalar (2) ve belirsiz (255)",
    ).save(p4, format="PNG", compress_level=6)
    _render_color_mask(mask, geojson, sid).save(p5, format="PNG", compress_level=6)
    _render_zoom_crops(t1_rgb, t2_rgb, geojson, sid).save(p6, format="PNG", compress_level=6)

    return {
        "01_t1_rgb": p1,
        "02_t2_rgb": p2,
        "03_t1_lost_polygons": p3,
        "04_t2_new_polygons": p4,
        "05_color_reference_mask": p5,
        "06_zoom_crops": p6,
    }


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f"{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
        tmp_path.replace(target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _atomic_write_mask_png(mask: np.ndarray, target: Path) -> str:
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Expected 2D uint8 grayscale mask")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=target.parent,
            prefix=f"{target.stem}.",
            suffix=".tmp.png",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        Image.fromarray(mask, mode="L").save(tmp_path, format="PNG", compress_level=6)
        sha = pcs.sha256_file(tmp_path)
        tmp_path.replace(target)
        tmp_path = None
        return sha
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def finalize_scene_label_artifacts(
    scene_dir: Path,
    geojson: dict,
    *,
    labeler: str,
    labeling_method: str,
    review_dir: Path | None = None,
    qa_auditor: str | None = None,
    qa_status: str = "pending_independent_qa",
    qa_notes: str = "",
) -> dict:
    """Validate & atomically write polygons.geojson, label.png, updated metadata.json,
    and 6 numbered review visuals. Always enforces reviewed=False and never creates freeze.json."""
    scene_dir = Path(scene_dir)
    meta_path = scene_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    width = int(meta["width"])
    height = int(meta["height"])

    mask = rasterize_polygons(geojson, width=width, height=height)
    label_summary = s25b.summarize_label_mask(mask)

    geojson_path = scene_dir / "polygons.geojson"
    label_path = scene_dir / "label.png"
    _atomic_write_text(geojson_path, json.dumps(geojson, indent=2, ensure_ascii=False) + "\n")
    label_sha = _atomic_write_mask_png(mask, label_path)

    # Confirm strict compatibility with tinycd_loss_masks.read_mask
    verified_mask = tlm.read_mask(label_path, (0, 1, 2, 255))
    if verified_mask.shape != (height, width):
        raise ValueError(f"Mask dimension mismatch: {verified_mask.shape} != {(height, width)}")

    t1_sha = pcs.sha256_file(scene_dir / "t1.png")
    t2_sha = pcs.sha256_file(scene_dir / "t2.png")
    geojson_sha = pcs.sha256_file(geojson_path)

    counts = defaultdict(int)
    for feat in geojson["features"]:
        counts[int(feat["properties"]["class_code"])] += 1

    meta["reviewed"] = False
    meta["reviewer"] = "pending_human_review"
    meta["labeling_status"] = "agent_labeled_awaiting_human_review"
    meta["labeling_method"] = labeling_method
    meta["labeler"] = labeler
    meta["qa_auditor"] = qa_auditor or "pending_independent_qa"
    meta["qa_status"] = qa_status
    if qa_notes:
        meta["qa_notes"] = qa_notes
    meta["labeled_counts"] = {
        "lost_buildings": int(counts[1]),
        "new_buildings": int(counts[2]),
        "uncertain_regions": int(counts[255]),
        "total_polygons": int(len(geojson["features"])),
    }
    meta["label_pixel_summary"] = {
        **label_summary,
        "uncertain_percent": round(label_summary["uncertain_ratio"] * 100.0, 4),
    }

    rel_dir = f"runs/stage25/labels/{meta['id']}"
    files = meta.setdefault("files", {})
    files.setdefault("t1", {})["sha256"] = t1_sha
    files.setdefault("t2", {})["sha256"] = t2_sha
    files["label"] = {"path": f"{rel_dir}/label.png", "sha256": label_sha}
    files["polygons"] = {"path": f"{rel_dir}/polygons.geojson", "sha256": geojson_sha}

    _atomic_write_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    if review_dir is not None:
        render_scene_review_pack(scene_dir, review_dir, geojson=geojson)

    return meta


def build_review_gallery(
    manifest_path: Path = s25b.DEFAULT_EVAL_MANIFEST,
    labels_root: Path = s25b.DEFAULT_LABELS_ROOT,
    review_root: Path = DEFAULT_REVIEW_ROOT,
    disagreements_path: Path | None = None,
) -> Path:
    """Build a self-contained offline HTML visual review gallery (zero external URLs)."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    review_root = Path(review_root)
    review_root.mkdir(parents=True, exist_ok=True)

    disagreements: list[dict] = []
    if disagreements_path and Path(disagreements_path).is_file():
        raw_d = json.loads(Path(disagreements_path).read_text(encoding="utf-8"))
        disagreements = raw_d.get("disagreements", []) if isinstance(raw_d, dict) else raw_d

    scene_records = []
    total_pos_px = 0
    for entry in manifest["scenes"]:
        sid = entry["id"]
        meta_path = Path(labels_root) / sid / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        px_sum = meta.get("label_pixel_summary") or {}
        cp = px_sum.get("class_pixels") or {"0": 0, "1": 0, "2": 0, "255": 0}
        pos_px = int(cp.get("1", 0)) + int(cp.get("2", 0))
        total_pos_px += pos_px
        scene_records.append((meta, pos_px))

    total_lost = sum((m.get("labeled_counts") or {}).get("lost_buildings", 0) for m, _ in scene_records)
    total_new = sum((m.get("labeled_counts") or {}).get("new_buildings", 0) for m, _ in scene_records)
    total_unc = sum((m.get("labeled_counts") or {}).get("uncertain_regions", 0) for m, _ in scene_records)
    freeze_exists = (Path(labels_root) / "freeze.json").exists()
    all_unreviewed = all(m.get("reviewed") is False for m, _ in scene_records)

    table_rows = []
    scene_cards = []
    for meta, pos_px in scene_records:
        sid = meta["id"]
        lc = meta.get("labeled_counts") or {}
        px_sum = meta.get("label_pixel_summary") or {}
        cp = px_sum.get("class_pixels") or {"0": 0, "1": 0, "2": 0, "255": 0}
        share_pct = (100.0 * pos_px / total_pos_px) if total_pos_px else 0.0
        unc_pct = float(px_sum.get("uncertain_percent", 0.0))
        align_px = (meta.get("alignment") or {}).get("measured_shift_px", {}).get("euclidean_px", 0.0)

        table_rows.append(
            f"<tr>"
            f"<td><a href='#scene-{html.escape(sid)}'>{html.escape(meta.get('display_name_tr', sid))}</a></td>"
            f"<td><code>{html.escape(meta.get('scenario_bucket', ''))}</code></td>"
            f"<td>{html.escape(meta['t1_date'])} &rarr; {html.escape(meta['t2_date'])}</td>"
            f"<td class='num'>{align_px:.3f} px</td>"
            f"<td class='num'>{lc.get('lost_buildings', 0)}</td>"
            f"<td class='num'>{lc.get('new_buildings', 0)}</td>"
            f"<td class='num'>{lc.get('uncertain_regions', 0)} ({unc_pct:.2f}%)</td>"
            f"<td class='num'>{pos_px:,} ({share_pct:.1f}%)</td>"
            f"<td><span class='badge badge-warn'>reviewed=false</span></td>"
            f"</tr>"
        )

        # Six numbered review images (relative to review_root)
        img_specs = [
            ("01_t1_rgb.png", f"1. T1 RGB ({meta['t1_date']})"),
            ("02_t2_rgb.png", f"2. T2 RGB ({meta['t2_date']})"),
            ("03_t1_lost_polygons.png", "3. T1 Kaybolan Poligonlar (1) + Belirsiz (255)"),
            ("04_t2_new_polygons.png", "4. T2 Yeni Poligonlar (2) + Belirsiz (255)"),
            ("05_color_reference_mask.png", "5. Renkli Referans Maskesi"),
            ("06_zoom_crops.png", "6. Yakinlastirilmis Cati Kontrolleri"),
        ]
        imgs_html = []
        for fname, caption in img_specs:
            rel_src = f"{sid}/{fname}"
            imgs_html.append(
                f"<figure class='shot'>"
                f"<img src='{html.escape(rel_src)}' alt='{html.escape(caption)}' loading='lazy' onclick='openLightbox(this.src, this.alt)'/>"
                f"<figcaption>{html.escape(caption)}</figcaption>"
                f"</figure>"
            )

        qa_notes = html.escape(str(meta.get("qa_notes", "Bagimsiz QA notu yok.")))
        label_sha = html.escape(str((meta.get("files") or {}).get("label", {}).get("sha256", ""))[:16])
        scene_cards.append(
            f"<section class='card' id='scene-{html.escape(sid)}'>"
            f"<div class='card-head'>"
            f"<div><h2>{html.escape(meta.get('display_name_tr', sid))}</h2>"
            f"<p class='sub'><code>{html.escape(sid)}</code> &middot; {html.escape(meta.get('scenario_bucket', ''))} "
            f"&middot; {html.escape(meta['t1_date'])} &rarr; {html.escape(meta['t2_date'])} "
            f"&middot; Hizalama: {align_px:.3f} px &middot; label SHA-256: <code>{label_sha}...</code></p></div>"
            f"<div class='badges'>"
            f"<span class='badge badge-red'>Kaybolan: {lc.get('lost_buildings', 0)} ({int(cp.get('1', 0)):,} px)</span>"
            f"<span class='badge badge-cyan'>Yeni: {lc.get('new_buildings', 0)} ({int(cp.get('2', 0)):,} px)</span>"
            f"<span class='badge badge-amber'>Belirsiz: {lc.get('uncertain_regions', 0)} ({unc_pct:.2f}%)</span>"
            f"</div></div>"
            f"<p class='meta-line'><strong>Etiketleyen:</strong> {html.escape(str(meta.get('labeler', '')))} &middot; "
            f"<strong>Bagimsiz QA:</strong> {html.escape(str(meta.get('qa_auditor', '')))} ({html.escape(str(meta.get('qa_status', '')))}) &middot; "
            f"<strong>Insan incelemesi:</strong> reviewed={str(meta.get('reviewed')).lower()}</p>"
            f"<p class='qa-note'><strong>QA Ozeti:</strong> {qa_notes}</p>"
            f"<div class='grid'>{''.join(imgs_html)}</div>"
            f"</section>"
        )

    disagree_rows = []
    for d in disagreements:
        disagree_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(str(d.get('scene_id', '')))}</code></td>"
            f"<td><code>{html.escape(str(d.get('building_id', '-')))}</code></td>"
            f"<td>{html.escape(str(d.get('category', '')))}</td>"
            f"<td>{html.escape(str(d.get('finding', '')))}</td>"
            f"<td>{html.escape(str(d.get('resolution', '')))}</td>"
            f"</tr>"
        )
    disagree_section = (
        "<section class='card'><h2>Bagimsiz QA Anlasmazlik ve Duzeltme Listesi</h2>"
        "<table><thead><tr><th>Sahne</th><th>Bina/Bolge</th><th>Kategori</th><th>QA Bulgusu</th><th>Durum / Karar</th></tr></thead>"
        f"<tbody>{''.join(disagree_rows) if disagree_rows else '<tr><td colspan=5>Kayitli anlasmazlik yok.</td></tr>'}</tbody></table></section>"
    )

    gallery_html = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Asama 2.5B-2 Insan Inceleme Galerisi</title>
<style>
:root {{
  --bg: #0f1318; --panel: #171d26; --border: #283241; --text: #edf2f7; --muted: #94a3b8;
  --red: #ef4444; --cyan: #06b6d4; --amber: #f59e0b; --green: #22c55e;
}}
body.light {{
  --bg: #f4f6f9; --panel: #ffffff; --border: #d8e0ea; --text: #141b24; --muted: #4b5563;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
header {{ padding: 20px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
header h1 {{ margin: 0; font-size: 20px; }}
.sub {{ color: var(--muted); font-size: 13px; margin: 4px 0 0; }}
button.theme {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 12px; cursor: pointer; font-size: 13px; }}
main {{ max-width: 1560px; margin: 0 auto; padding: 20px 24px 48px; }}
.banner {{ background: rgba(245, 158, 11, 0.14); border: 1px solid var(--amber); border-radius: 8px; padding: 12px 16px; margin-bottom: 18px; font-size: 14px; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
.kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }}
.kpi .v {{ font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }}
.kpi .l {{ font-size: 12px; color: var(--muted); }}
.card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 20px; }}
.card-head {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 10px; }}
.card h2 {{ margin: 0; font-size: 17px; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
.badge-red {{ background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45); }}
.badge-cyan {{ background: rgba(6, 182, 212, 0.18); color: #67e8f9; border: 1px solid rgba(6, 182, 212, 0.45); }}
.badge-amber {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }}
.badge-warn {{ background: rgba(245, 158, 11, 0.20); color: var(--amber); border: 1px solid var(--amber); }}
body.light .badge-red {{ color: #991b1b; }}
body.light .badge-cyan {{ color: #155e75; }}
body.light .badge-amber {{ color: #92400e; }}
.meta-line, .qa-note {{ font-size: 13px; color: var(--muted); margin: 8px 0; }}
.grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 12px; }}
@media (max-width: 1100px) {{ .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.shot {{ margin: 0; background: rgba(0,0,0,0.18); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
.shot img {{ width: 100%; height: auto; display: block; cursor: zoom-in; }}
.shot figcaption {{ padding: 6px 9px; font-size: 12px; color: var(--muted); border-top: 1px solid var(--border); }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
th {{ color: var(--muted); font-weight: 600; }}
td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
a {{ color: #38bdf8; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
#lightbox {{ position: fixed; inset: 0; background: rgba(0,0,0,0.88); display: none; align-items: center; justify-content: center; flex-direction: column; z-index: 1000; padding: 20px; }}
#lightbox.open {{ display: flex; }}
#lightbox img {{ max-width: 96vw; max-height: 88vh; border: 1px solid #475569; border-radius: 6px; }}
#lightbox p {{ color: #e2e8f0; margin-top: 10px; font-size: 14px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Asama 2.5B-2: Bagimsiz Bina Kaybi Veri Seti Inceleme Galerisi</h1>
    <p class="sub">Cevrimdisi insan inceleme paketi &middot; Model tahmini icermez &middot; Tum etiketler ajan uretimi + bagimsiz ajan QA denetiminden gecmistir</p>
  </div>
  <button class="theme" onclick="document.body.classList.toggle('light')">Acik / Koyu Tema</button>
</header>
<main>
  <div class="banner">
    <strong>Durum:</strong> Insan incelemesi bekleniyor. Tum sahnelerde <code>reviewed={str(not all_unreviewed).lower()}</code> (hepsi <code>false</code>: {str(all_unreviewed).lower()}), <code>freeze.json</code> mevcut degil ({str(not freeze_exists).lower()}). Gorsellere tiklayarak tam boyutta inceleyebilirsiniz.
  </div>
  <div class="kpis">
    <div class="kpi"><div class="v">{len(scene_records)}</div><div class="l">Bagimsiz Sahne</div></div>
    <div class="kpi"><div class="v">{total_lost}</div><div class="l">Kaybolan Bina (Sinif 1)</div></div>
    <div class="kpi"><div class="v">{total_new}</div><div class="l">Yeni Bina (Sinif 2)</div></div>
    <div class="kpi"><div class="v">{total_unc}</div><div class="l">Belirsiz Bolge (Sinif 255)</div></div>
    <div class="kpi"><div class="v">{total_pos_px:,}</div><div class="l">Toplam Pozitif Piksel (1+2)</div></div>
  </div>
  <section class="card">
    <h2>Sahne Ozeti ve Pozitif Piksel Paylari</h2>
    <table>
      <thead>
        <tr>
          <th>Sahne</th><th>Kategori</th><th>Tarihler</th><th>Hizalama</th>
          <th>Kaybolan</th><th>Yeni</th><th>Belirsiz (255)</th><th>Pozitif Piksel (Pay)</th><th>Onay</th>
        </tr>
      </thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
  </section>
  {disagree_section}
  {''.join(scene_cards)}
</main>
<div id="lightbox" onclick="this.classList.remove('open')">
  <img id="lb-img" src="" alt=""/>
  <p id="lb-cap"></p>
</div>
<script>
function openLightbox(src, cap) {{
  document.getElementById('lb-img').src = src;
  document.getElementById('lb-cap').textContent = cap;
  document.getElementById('lightbox').classList.add('open');
}}
document.addEventListener('keydown', function(e) {{
  if (e.key === 'Escape') document.getElementById('lightbox').classList.remove('open');
}});
</script>
</body>
</html>
"""
    out_path = review_root / "gallery.html"
    _atomic_write_text(out_path, gallery_html)
    return out_path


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-gallery", action="store_true")
    parser.add_argument("--export-annotations", action="store_true")
    parser.add_argument("--verify-annotations", action="store_true")
    parser.add_argument("--restore-annotations", action="store_true")
    parser.add_argument("--manifest", type=Path, default=s25b.DEFAULT_EVAL_MANIFEST)
    parser.add_argument("--labels-root", type=Path, default=s25b.DEFAULT_LABELS_ROOT)
    parser.add_argument("--package-root", type=Path, default=DEFAULT_ANNOTATION_PACKAGE_ROOT)
    parser.add_argument("--review-root", type=Path, default=DEFAULT_REVIEW_ROOT)
    parser.add_argument("--disagreements", type=Path, default=None)
    parser.add_argument("--scene", action="append", dest="scenes")
    args = parser.parse_args(argv)
    if args.export_annotations:
        res = export_portable_annotations(
            labels_root=args.labels_root,
            package_root=args.package_root,
            manifest_path=args.manifest,
            scene_ids=args.scenes,
        )
        print(f"Exported {len(res)} portable annotation scenes to {args.package_root}")
        return 0
    if args.verify_annotations:
        res = verify_annotation_package(
            package_root=args.package_root,
            manifest_path=args.manifest,
            scene_ids=args.scenes,
        )
        print(f"Verified {len(res)} portable annotation scenes in {args.package_root}")
        return 0
    if args.restore_annotations:
        res = restore_annotations_from_package(
            package_root=args.package_root,
            labels_root=args.labels_root,
            manifest_path=args.manifest,
            scene_ids=args.scenes,
        )
        conflicts = [sid for sid, info in res.items() if info["status"] == "conflict"]
        for sid, info in res.items():
            print(f"[{info['status'].upper()}] {sid}")
        if conflicts:
            print(f"Conflicts detected (not overwritten): {conflicts}")
            return 1
        return 0
    if args.build_gallery:
        out = build_review_gallery(
            manifest_path=args.manifest,
            labels_root=args.labels_root,
            review_root=args.review_root,
            disagreements_path=args.disagreements,
        )
        print(f"Gallery written: {out}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
