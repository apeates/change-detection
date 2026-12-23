"""Stage 2.5B-2 labeling facade exporting geometry, review, package, and CLI utilities."""

from __future__ import annotations

from change_detection.paths import REPO_ROOT
from change_detection.scenes.labeling.geometry import (
    CLASS_NAMES,
    MASK_PALETTE,
    build_polygons_geojson,
    check_geometry_pixel_ring_consistency,
    enforce_rfc7946_ring,
    enforce_rfc7946_winding,
    ensure_closed_ring,
    normalize_geojson_rfc7946,
    pixel_ring_to_wgs84,
    rasterize_polygons,
    ring_equivalence_error,
    ring_signed_area,
    validate_polygons_geojson,
    wgs84_ring_to_pixel,
)
from change_detection.scenes.labeling.package import (
    DEFAULT_ANNOTATION_PACKAGE_ROOT,
    PORTABLE_CLASS_MAP,
    export_portable_annotations,
    restore_annotations_from_package,
    verify_annotation_package,
)
from change_detection.scenes.labeling.review import (
    DEFAULT_REVIEW_ROOT,
    build_review_gallery,
    finalize_scene_label_artifacts,
    render_scene_review_pack,
)


def main(argv: list[str] | None = None) -> int:
    from change_detection.scenes.labeling.cli import main as _cli_main

    return _cli_main(argv)


__all__ = [
    "CLASS_NAMES",
    "DEFAULT_ANNOTATION_PACKAGE_ROOT",
    "DEFAULT_REVIEW_ROOT",
    "MASK_PALETTE",
    "PORTABLE_CLASS_MAP",
    "REPO_ROOT",
    "build_polygons_geojson",
    "build_review_gallery",
    "check_geometry_pixel_ring_consistency",
    "enforce_rfc7946_ring",
    "enforce_rfc7946_winding",
    "ensure_closed_ring",
    "export_portable_annotations",
    "finalize_scene_label_artifacts",
    "main",
    "normalize_geojson_rfc7946",
    "pixel_ring_to_wgs84",
    "rasterize_polygons",
    "render_scene_review_pack",
    "restore_annotations_from_package",
    "ring_equivalence_error",
    "ring_signed_area",
    "validate_polygons_geojson",
    "verify_annotation_package",
    "wgs84_ring_to_pixel",
]
