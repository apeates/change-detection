"""CLI entry point for Stage 2.5B-2 labeling, gallery, and portable annotation packages."""

from __future__ import annotations

import argparse
from pathlib import Path

from change_detection.scenes import stage25b_loss_eval as s25b
from change_detection.scenes.labeling.package import (
    DEFAULT_ANNOTATION_PACKAGE_ROOT,
    export_portable_annotations,
    restore_annotations_from_package,
    verify_annotation_package,
)
from change_detection.scenes.labeling.review import (
    DEFAULT_REVIEW_ROOT,
    build_review_gallery,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2.5B-2 pixel-level roof polygon GeoJSON, lossless mask rasterization, "
            "visual review gallery, and portable annotation package utilities."
        )
    )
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
