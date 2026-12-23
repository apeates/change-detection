"""Download, align, and verify real external bi-temporal NAIP RGB orthophoto scenes.

Reads only the required Cloud-Optimized GeoTIFF (COG) windows over HTTP range
requests via rasterio/WarpedVRT onto identical CRS, pixel size, and pixel grid,
writes deterministic RGB PNGs under ``artifacts/custom_scenes/<scene_id>/``, and
skips already-verified files (matching SHA-256) without making any network calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import ssl
import sys
from tempfile import NamedTemporaryFile
import urllib.request

import certifi
import numpy as np
from PIL import Image
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT


from change_detection.paths import (
    CUSTOM_SCENES_CONFIG,
    CUSTOM_SCENES_ROOT,
    REPO_ROOT,
)


DEFAULT_MANIFEST_PATH = CUSTOM_SCENES_CONFIG
DEFAULT_OUTPUT_ROOT = CUSTOM_SCENES_ROOT
PC_SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"
MAX_ALLOWED_WINDOW_BYTES = 50 * 1024 * 1024  # 50 MB safety cap per windowed read
USER_AGENT = "change-detection-custom-scenes/1.0"


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_custom_scene_catalog(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict:
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def scene_paths(
    scene: dict,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> tuple[Path, Path, Path]:
    scene_dir = Path(output_root) / scene["id"]
    return scene_dir / "t1.png", scene_dir / "t2.png", scene_dir / "metadata.json"


def _expected_hash(scene: dict, key: str) -> str:
    return str(scene.get("files", {}).get(key, {}).get("sha256", "")).strip().lower()


def _check_scene_ready_with_hashes(
    scene: dict,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    verify_hash: bool = True,
) -> tuple[bool, str, dict[str, str]]:
    t1_path, t2_path, meta_path = scene_paths(scene, output_root=output_root)
    for required in (t1_path, t2_path, meta_path):
        if not required.is_file():
            return False, f"missing {required.name}", {}
    hashes: dict[str, str] = {}
    if verify_hash:
        for key, file_path in (("t1", t1_path), ("t2", t2_path)):
            expected = _expected_hash(scene, key)
            if not expected:
                return False, f"missing expected sha256 for {key}", {}
            actual = sha256_file(file_path)
            if actual != expected:
                return False, f"sha256 mismatch on {file_path.name} ({actual[:12]} != {expected[:12]})", {}
            hashes[key] = actual
    return True, "verified", hashes


def is_scene_ready(
    scene: dict,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    verify_hash: bool = True,
) -> tuple[bool, str]:
    ready, reason, _ = _check_scene_ready_with_hashes(
        scene, output_root=output_root, verify_hash=verify_hash
    )
    return ready, reason


def _fetch_json(url: str) -> dict:
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_naip_sas_token() -> str:
    payload = _fetch_json(PC_SAS_TOKEN_URL)
    token = payload.get("token")
    if not token:
        raise RuntimeError("Planetary Computer SAS endpoint returned no token")
    return str(token)


def _sign_url(href: str, token: str) -> str:
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{token}"


def _read_aligned_cog_rgb(
    asset_url: str,
    sas_token: str,
    crs_code: str,
    utm_bbox: list[float],
    width: int,
    height: int,
    resolution: float,
) -> tuple[np.ndarray, dict]:
    minx, miny, maxx, maxy = (float(v) for v in utm_bbox)
    expected_w = round((maxx - minx) / resolution)
    expected_h = round((maxy - miny) / resolution)
    if expected_w != width or expected_h != height:
        raise ValueError(
            f"Bounding box ({expected_w}x{expected_h}) does not match target dimensions ({width}x{height})"
        )
    estimated_bytes = width * height * 3
    if estimated_bytes > MAX_ALLOWED_WINDOW_BYTES:
        raise ValueError(
            f"Requested window ({estimated_bytes} bytes) exceeds safety limit ({MAX_ALLOWED_WINDOW_BYTES})"
        )

    dst_crs = CRS.from_string(crs_code)
    dst_transform = from_origin(minx, maxy, resolution, resolution)
    signed_url = _sign_url(asset_url, sas_token)

    env_opts = {
        "CURL_CA_BUNDLE": certifi.where(),
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    }
    with rasterio.Env(**env_opts):
        with rasterio.open(signed_url) as src:
            if not src.is_tiled:
                raise RuntimeError(f"Source GeoTIFF is not tiled/COG: {asset_url}")
            if src.crs != dst_crs:
                raise RuntimeError(f"Unexpected CRS {src.crs}; expected {dst_crs}")
            bounds = src.bounds
            if not (
                minx >= bounds.left
                and maxx <= bounds.right
                and miny >= bounds.bottom
                and maxy <= bounds.top
            ):
                raise RuntimeError(
                    f"Requested bbox {utm_bbox} falls outside source bounds {bounds}"
                )
            src_info = {
                "crs": str(src.crs),
                "native_res": [float(src.res[0]), float(src.res[1])],
                "native_shape": [int(src.height), int(src.width)],
                "dtype": str(src.dtypes[0]),
                "band_count": int(src.count),
                "is_tiled": bool(src.is_tiled),
                "block_shape": list(src.block_shapes[0]),
            }
            with WarpedVRT(
                src,
                crs=dst_crs,
                transform=dst_transform,
                width=width,
                height=height,
                resampling=Resampling.bilinear,
            ) as vrt:
                rgb = vrt.read([1, 2, 3])
    array = np.transpose(rgb, (1, 2, 0)).astype(np.uint8)
    if array.shape != (height, width, 3):
        raise RuntimeError(f"Unexpected output array shape {array.shape}")
    return array, src_info


def _stage_deterministic_png(array: np.ndarray, target_path: Path) -> tuple[Path, str]:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=target_path.parent,
        prefix=f"{target_path.stem}.",
        suffix=".tmp.png",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
    try:
        Image.fromarray(array, mode="RGB").save(tmp_path, format="PNG", compress_level=6)
        return tmp_path, sha256_file(tmp_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _stage_scene_metadata(
    scene: dict,
    meta_path: Path,
    t1_sha: str,
    t2_sha: str,
    src_info: dict | None = None,
) -> Path:
    record = json.loads(json.dumps(scene))
    record.setdefault("files", {}).setdefault("t1", {})["sha256"] = t1_sha
    record.setdefault("files", {}).setdefault("t2", {})["sha256"] = t2_sha
    if src_info is not None:
        record["source_raster_verification"] = src_info
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=meta_path.parent,
        prefix=f"{meta_path.stem}.",
        suffix=".tmp.json",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        handle.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return tmp_path


def prepare_custom_scenes(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    output_root: Path | None = None,
    scene_ids: list[str] | None = None,
    force: bool = False,
    check_only: bool = False,
    update_hashes: bool = False,
) -> dict[str, dict]:
    catalog = load_custom_scene_catalog(manifest_path)
    resolved_root = (
        Path(output_root)
        if output_root is not None
        else REPO_ROOT / catalog.get("output_root", "artifacts/custom_scenes")
    )
    scenes = catalog["scenes"]
    if scene_ids:
        wanted = set(scene_ids)
        scenes = [s for s in scenes if s["id"] in wanted]
        missing = wanted - {s["id"] for s in scenes}
        if missing:
            raise ValueError(f"Unknown scene id(s): {sorted(missing)}")

    results: dict[str, dict] = {}
    sas_token: str | None = None
    manifest_changed = False

    for scene in scenes:
        sid = scene["id"]
        t1_path, t2_path, meta_path = scene_paths(scene, output_root=resolved_root)
        ready, reason, verified_hashes = _check_scene_ready_with_hashes(
            scene, output_root=resolved_root, verify_hash=not update_hashes
        )
        if ready and not force:
            results[sid] = {
                "status": "skipped_verified",
                "t1": str(t1_path),
                "t2": str(t2_path),
                "metadata": str(meta_path),
                "t1_sha256": verified_hashes.get("t1") or sha256_file(t1_path),
                "t2_sha256": verified_hashes.get("t2") or sha256_file(t2_path),
            }
            print(f"[SKIP] {sid}: already verified (SHA-256 match, no network call)")
            continue

        if check_only:
            results[sid] = {"status": "failed_check", "reason": reason}
            print(f"[FAIL] {sid}: {reason}")
            continue

        if sas_token is None:
            print("Requesting Microsoft Planetary Computer NAIP SAS token...")
            sas_token = _fetch_naip_sas_token()

        print(
            f"[PREP] {sid}: reading aligned {scene['width']}x{scene['height']} "
            f"@ {scene['target_resolution_m']} m/px ({scene['crs']}) "
            f"[{scene['t1_date']} -> {scene['t2_date']}]"
        )
        t1_arr, t1_info = _read_aligned_cog_rgb(
            asset_url=scene["t1_asset_url"],
            sas_token=sas_token,
            crs_code=scene["crs"],
            utm_bbox=scene["utm_bbox"],
            width=int(scene["width"]),
            height=int(scene["height"]),
            resolution=float(scene["target_resolution_m"]),
        )
        t2_arr, t2_info = _read_aligned_cog_rgb(
            asset_url=scene["t2_asset_url"],
            sas_token=sas_token,
            crs_code=scene["crs"],
            utm_bbox=scene["utm_bbox"],
            width=int(scene["width"]),
            height=int(scene["height"]),
            resolution=float(scene["target_resolution_m"]),
        )

        t1_tmp: Path | None = None
        t2_tmp: Path | None = None
        meta_tmp: Path | None = None
        try:
            t1_tmp, t1_sha = _stage_deterministic_png(t1_arr, t1_path)
            t2_tmp, t2_sha = _stage_deterministic_png(t2_arr, t2_path)

            expected_t1 = _expected_hash(scene, "t1")
            expected_t2 = _expected_hash(scene, "t2")
            if update_hashes:
                scene["files"]["t1"]["sha256"] = t1_sha
                scene["files"]["t2"]["sha256"] = t2_sha
                manifest_changed = True
            else:
                if expected_t1 and t1_sha != expected_t1:
                    raise RuntimeError(
                        f"{sid} t1.png SHA-256 mismatch after download: {t1_sha} != {expected_t1}"
                    )
                if expected_t2 and t2_sha != expected_t2:
                    raise RuntimeError(
                        f"{sid} t2.png SHA-256 mismatch after download: {t2_sha} != {expected_t2}"
                    )

            meta_tmp = _stage_scene_metadata(
                scene,
                meta_path,
                t1_sha=t1_sha,
                t2_sha=t2_sha,
                src_info={"t1": t1_info, "t2": t2_info},
            )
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
        results[sid] = {
            "status": "prepared",
            "t1": str(t1_path),
            "t2": str(t2_path),
            "metadata": str(meta_path),
            "t1_sha256": t1_sha,
            "t2_sha256": t2_sha,
        }
        print(f"  -> wrote {_display_path(t1_path)} (sha256={t1_sha[:16]}...)")
        print(f"  -> wrote {_display_path(t2_path)} (sha256={t2_sha[:16]}...)")
        print(f"  -> wrote {_display_path(meta_path)}")

    if update_hashes and manifest_changed:
        target_manifest = Path(manifest_path)
        target_manifest.parent.mkdir(parents=True, exist_ok=True)
        tmp_manifest: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target_manifest.parent,
                prefix=f"{target_manifest.stem}.",
                suffix=".tmp.json",
                delete=False,
            ) as handle:
                tmp_manifest = Path(handle.name)
                handle.write(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
                handle.flush()
            tmp_manifest.replace(target_manifest)
            tmp_manifest = None
        finally:
            if tmp_manifest is not None:
                tmp_manifest.unlink(missing_ok=True)
        print(f"Updated SHA-256 hashes in {manifest_path}")

    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and verify real external bi-temporal NAIP RGB orthophoto pairs."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to custom_scenes.json manifest.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Override output root directory (default from manifest).",
    )
    parser.add_argument(
        "--scene",
        action="append",
        dest="scenes",
        help="Prepare or verify only the specified scene id (may be repeated).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and rewrite scenes even if already verified.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify local files and SHA-256 hashes offline without downloading.",
    )
    parser.add_argument(
        "--update-hashes",
        action="store_true",
        help="Record freshly computed SHA-256 hashes back into the manifest.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
    results = prepare_custom_scenes(
        manifest_path=args.manifest,
        output_root=args.output_root,
        scene_ids=args.scenes,
        force=args.force,
        check_only=args.check_only,
        update_hashes=args.update_hashes,
    )
    failed = [sid for sid, info in results.items() if info["status"] == "failed_check"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
