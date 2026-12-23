"""Run a two-method OSCD RGB pilot on the first complete training city."""

import argparse
from io import BytesIO
import json
import re
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
import torch

from change_detection.constants import SIAMESE_SHA256
from change_detection.data.levir_tiles import TILE_SIZE
from change_detection.evaluation.benchmark_levir import otsu_threshold
from change_detection.evaluation.evaluate_bit import checkpoint_hash
from change_detection.evaluation.evaluate_unet import predict_logits
from change_detection.evaluation.metrics import change_counts, metrics_from_counts
from change_detection.models.unet_inference import load_unet_model as load_model

RGB = ("B04", "B03", "B02")
NODATA = 255


def extract_city(images, labels, staging):
    image_members = {PurePosixPath(name): name for name in images.namelist() if not name.endswith("/")}
    label_members = {PurePosixPath(name): name for name in labels.namelist() if not name.endswith("/")}
    train_list = next(path for path in image_members if path.name == "train.txt")
    cities = images.read(image_members[train_list]).decode("utf-8-sig").replace(",", " ").split()
    for city in sorted(set(cities)):
        bands = []
        for date in (1, 2):
            for band in RGB:
                matches = [path for path in image_members if path.parent.name == f"imgs_{date}_rect"
                           and path.parent.parent.name == city and path.suffix.lower() in (".tif", ".tiff")
                           and re.search(rf"{band}$", path.stem, re.IGNORECASE)]
                if len(matches) == 1:
                    bands.append(matches[0])
        masks = [path for path in label_members if path.parent.name == "cm"
                 and path.parent.parent.name == city and path.name.lower() == f"{city.lower()}-cm.tif"]
        preview = next((path for path in label_members if path.parent.name == "cm"
                        and path.parent.parent.name == city and path.name == "cm.png"), None)
        if len(bands) == 6 and len(masks) == 1 and preview is not None:
            originals = []
            for band in RGB:
                matches = [path for path in image_members if path.parent.name == "imgs_1"
                           and path.parent.parent.name == city and path.suffix.lower() == ".tif"
                           and path.stem.upper().endswith(band)]
                if len(matches) != 1:
                    break
                originals.append(matches[0])
            if len(originals) != 3:
                continue
            paths = []
            for index, member in enumerate([*bands, masks[0], *originals]):
                archive, members = (images, image_members) if index != 6 else (labels, label_members)
                target = staging / f"{index}.tif"
                target.write_bytes(archive.read(members[member]))
                paths.append(target)
            dates = next((path for path in image_members if path.name == "dates.txt"
                          and path.parent.name == city), None)
            with Image.open(BytesIO(labels.read(label_members[preview]))) as image:
                label_preview = np.array(image.convert("L"))
            return city, paths, [str(path) for path in [*bands, masks[0], *originals, preview]], (
                images.read(image_members[dates]).decode().strip().splitlines() if dates else []), label_preview
    raise ValueError("OSCD training list has no complete RGB pair with a TIFF label.")


def read_aligned(path, grid, registered_grid, *, categorical=False):
    height, width = grid["height"], grid["width"]
    with rasterio.open(path) as src:
        source_crs, transform = src.crs, src.transform
        if source_crs is None or transform.is_identity:
            if source_crs is not None or not transform.is_identity or src.shape != registered_grid["shape"]:
                raise ValueError(f"{path}: missing verifiable georeferencing.")
            source_crs, transform = registered_grid["crs"], registered_grid["transform"]
        raw = src.read(1).astype(np.float32)
        source_valid = (src.read_masks(1) != 0) & np.isfinite(raw)
        if not categorical and src.nodata is None:
            source_valid &= raw != 0  # Sentinel-2 zero DN is no data.
        raw[~source_valid] = np.nan
        if (source_crs, transform, src.height, src.width) == (grid["crs"], grid["transform"], height, width):
            return raw, source_valid
        values = np.full((height, width), np.nan, dtype=np.float32)
        valid = np.zeros((height, width), dtype=np.uint8)
        spatial = dict(src_transform=transform, src_crs=source_crs,
                       dst_transform=grid["transform"], dst_crs=grid["crs"])
        reproject(raw, values, **spatial, src_nodata=np.nan, dst_nodata=np.nan,
                  resampling=Resampling.nearest if categorical else Resampling.bilinear)
        reproject(source_valid.astype(np.uint8), valid, **spatial, resampling=Resampling.nearest)
        return values, (valid != 0) & np.isfinite(values)


def scale_rgb(before, after, valid):
    limits = np.percentile(np.concatenate((before[valid], after[valid])), (2, 98), axis=0)
    low, high = limits
    span = np.where(high > low, high - low, 1)
    scaled = []
    for image in (before, after):
        values = np.zeros(image.shape, dtype=np.float32)
        values[valid] = np.clip((image[valid] - low) / span, 0, 1)
        scaled.append(values)
    return *scaled, limits.tolist()


def score_siamese(model, before, after):
    height, width = before.shape[:2]
    pad = ((0, -height % TILE_SIZE), (0, -width % TILE_SIZE), (0, 0))
    rgb = [np.pad(np.rint(image * 255).astype(np.uint8), pad, mode="edge") for image in (before, after)]
    shape = rgb[0].shape[:2]
    logits = predict_logits(model, *rgb, np.zeros(shape, dtype=bool), 2, "cpu")
    return torch.from_numpy(logits[:height, :width]).sigmoid().numpy()


def write_tif(path, values, grid, *, nodata=None, valid=None):
    bands = values[None, ...] if values.ndim == 2 else values.transpose(2, 0, 1)
    with rasterio.open(path, "w", driver="GTiff", count=len(bands), dtype=bands.dtype,
                       compress="deflate", nodata=nodata, **grid) as dataset:
        dataset.write(bands)
        if valid is not None:
            dataset.write_mask(valid.astype(np.uint8) * 255)
    with rasterio.open(path) as dataset:
        for key, value in grid.items():
            if getattr(dataset, key) != value:
                raise ValueError(f"{path}: output grid differs in {key}.")


def marked_errors(prediction, label, valid):
    panel = np.zeros((*valid.shape, 3), dtype=np.uint8)
    panel[~valid] = (90, 90, 90)
    panel[valid & prediction & label] = (0, 193, 133)
    panel[valid & prediction & ~label] = (255, 157, 50)
    panel[valid & ~prediction & label] = (167, 137, 250)
    return panel


def run(args):
    with TemporaryDirectory() as temporary, ZipFile(args.images) as images, ZipFile(args.labels) as labels:
        city, paths, sources, dates, preview = extract_city(images, labels, Path(temporary))
        # The published registration and label use the older image grid. Verify
        # the rectified T1 bands have identical pixels before inheriting it.
        with rasterio.open(paths[7]) as older:
            if older.crs is None or older.transform.is_identity:
                raise ValueError(f"{sources[7]}: missing georeference.")
            registered = {"crs": older.crs, "transform": older.transform, "shape": older.shape}
            for index in range(3):
                with rasterio.open(paths[7 + index]) as original, rasterio.open(paths[index]) as rectified:
                    if (original.crs != older.crs or original.transform != older.transform
                            or not np.array_equal(original.read(1), rectified.read(1))):
                        raise ValueError(f"{sources[index]}: cannot verify the older image grid.")
            if older.crs.is_projected and older.crs.linear_units_factor[1] == 1 and np.allclose(older.res, (10, 10)):
                grid = {key: getattr(older, key) for key in ("crs", "transform", "width", "height")}
            else:
                bounds = rasterio.warp.transform_bounds(older.crs, "EPSG:4326", *older.bounds)
                longitude, latitude = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
                zone = min(60, max(1, int((longitude + 180) // 6) + 1))
                crs = rasterio.crs.CRS.from_epsg((32600 if latitude >= 0 else 32700) + zone)
                transform, width, height = calculate_default_transform(
                    older.crs, crs, older.width, older.height, *older.bounds, resolution=10)
                grid = dict(crs=crs, transform=transform, width=width, height=height)
        with rasterio.open(paths[6]) as label_source:
            original_codes = label_source.read(1)
            label_valid = label_source.read_masks(1) != 0
        if preview.shape != original_codes.shape or not np.isin(preview[label_valid], (0, 255)).all():
            raise ValueError("The OSCD label visualization cannot verify the TIFF codes.")
        for unchanged, changed in ((0, 1), (1, 2)):
            if (np.isin(original_codes[label_valid], (unchanged, changed)).all()
                    and np.array_equal(original_codes[label_valid] == changed, preview[label_valid] == 255)):
                break
        else:
            raise ValueError("The OSCD TIFF label and the published PNG disagree.")
        layers = [read_aligned(path, grid, registered, categorical=index == 6)
                  for index, path in enumerate(paths[:7])]
    values, masks = zip(*layers)
    valid = np.logical_and.reduce(masks)
    if not valid.any():
        raise ValueError("The dates and reference have no common valid pixels.")
    reference = values[6] == changed
    before, after, limits = scale_rgb(np.stack(values[:3], -1), np.stack(values[3:6], -1), valid)
    cva = np.linalg.norm(after - before, axis=-1)
    bins = np.rint(cva / np.sqrt(3) * 255).astype(np.uint8)
    cva_limit = otsu_threshold(np.bincount(bins[valid], minlength=256))
    fingerprint = checkpoint_hash(args.checkpoint)
    if fingerprint != SIAMESE_SHA256:
        raise ValueError("Expected the checkpoint from the frozen LEVIR Siamese test.")
    model = load_model(args.checkpoint)
    if model.architecture != "siamese_unet":
        raise ValueError("Expected the frozen LEVIR Siamese U-Net checkpoint.")
    siamese = score_siamese(model, before, after)
    if not np.isfinite(siamese[valid]).all():
        raise ValueError("Siamese produced non-finite scores on valid pixels.")
    methods = {"cva": (cva, bins > cva_limit, cva_limit), "siamese": (siamese, siamese > 0.5, 0.5)}
    output = args.output_root / city
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / city
        staged.mkdir()
        for name, rgb in (("t1_rgb", before), ("t2_rgb", after)):
            write_tif(staged / f"{name}.tif", np.rint(rgb * 255).astype(np.uint8), grid, valid=valid)
        write_tif(staged / "valid_mask.tif", valid.astype(np.uint8), grid)
        write_tif(staged / "reference.tif", np.where(valid, reference, NODATA).astype(np.uint8), grid, nodata=NODATA)
        report = {"city": city, "split": "train", "sources": sources, "dates": dates,
                  "grid": {**grid, "crs": str(grid["crs"]), "transform": list(grid["transform"])},
                  "source_grid": {"crs": str(registered["crs"]), "transform": list(registered["transform"]),
                                  "shape": list(registered["shape"])},
                  "valid_pixels": int(valid.sum()), "positive_pixels": int((valid & reference).sum()),
                  "positive_fraction": float(reference[valid].mean()),
                  "cloud_mask": "No separate cloud mask supplied by the OSCD archive",
                  "label_source_codes": {"unchanged": unchanged, "changed": changed},
                  "rgb_percentiles": limits, "checkpoint_sha256": fingerprint,
                  "cva_threshold_units": "0–255 rounded bins over RGB distance range 0–sqrt(3)",
                  "methods": {}}
        for name, (score, prediction, threshold) in methods.items():
            counts = change_counts(prediction[valid], reference[valid])
            report["methods"][name] = {"threshold": threshold, **counts, **metrics_from_counts(**counts),
                                       "score_min": float(score[valid].min()),
                                       "score_max": float(score[valid].max())}
            write_tif(staged / f"{name}_score.tif", np.where(valid, score, -9999).astype(np.float32),
                      grid, nodata=-9999)
            write_tif(staged / f"{name}_mask.tif", np.where(valid, prediction, NODATA).astype(np.uint8),
                      grid, nodata=NODATA)
        figure, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
        for axis, title, panel in zip(axes.flat,
                                     ("T1", "T2", "OSCD label", "Common valid area", "CVA errors", "Siamese errors"),
                                     (before, after, reference & valid, valid,
                                      marked_errors(methods["cva"][1], reference, valid),
                                      marked_errors(methods["siamese"][1], reference, valid)), strict=True):
            axis.imshow(panel, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
            axis.set_title(title)
            axis.axis("off")
        figure.suptitle(f"{city} | Green: true change | Orange: false alarm | Purple: missed change")
        figure.savefig(staged / "comparison.png", dpi=140)
        plt.close(figure)
        (staged / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    print(json.dumps(report, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "labels", "checkpoint", "output-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
