"""GeoJSON / RFC 7946 validation, coordinate projection, and lossless polygon rasterization."""

from __future__ import annotations

import copy

import numpy as np
from PIL import Image, ImageDraw
from rasterio.crs import CRS
from rasterio.warp import transform as rio_transform

from change_detection.constants import SEMANTIC_COLORS_RGB


CLASS_NAMES = {
    1: "lost_building",
    2: "new_building",
    255: "uncertain",
}

MASK_PALETTE = {
    0: (30, 36, 44),                      # slate background / unchanged
    1: SEMANTIC_COLORS_RGB["ref_lost"],   # crimson: lost building (T1 -> absent in T2)
    2: SEMANTIC_COLORS_RGB["ref_new"],    # cyan: new building (absent in T1 -> T2)
    255: SEMANTIC_COLORS_RGB["excluded"], # amber: uncertain / occluded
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
    """Build an editable RFC 7946 GeoJSON FeatureCollection with exact pixel_rings."""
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
            "pixel_space_note": (
                "properties.pixel_rings holds exact [x, y] image-pixel coordinates used for "
                "lossless mask rasterization; geometry holds RFC 7946 WGS84 coordinates."
            ),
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
