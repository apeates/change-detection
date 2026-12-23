"""Freeze human-reviewed loss masks before inference and score exported binary masks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_mask(path, codes):
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"{path}: expected 8-bit grayscale")
        mask = np.array(image)
    if not np.isin(mask, codes).all():
        raise ValueError(f"{path}: unexpected mask values")
    return mask


def snapshot(root):
    scenes = {}
    seen = set()
    for scene in sorted(root.iterdir()):
        if not scene.is_dir() or scene.name.startswith("."):
            continue
        meta = json.loads((scene / "metadata.json").read_text())
        if meta.get("reviewed") is not True or not all(
            meta.get(key) for key in ("source", "license", "bbox", "t1_date", "t2_date",
                                      "alignment", "reviewer", "group")
        ) or meta["t1_date"] >= meta["t2_date"]:
            raise ValueError(f"{scene.name}: missing provenance, review or invalid chronology")
        label = read_mask(scene / "label.png", (0, 1, 2, 255))
        if np.all(label == 255):
            raise ValueError(f"{scene.name}: no evaluable pixels")
        for filename in ("t1.png", "t2.png"):
            with Image.open(scene / filename) as image:
                if image.mode != "RGB" or image.size != label.shape[::-1]:
                    raise ValueError(f"{scene.name}: input mismatch")
                key = hashlib.sha256(image.tobytes()).hexdigest()
                if key in seen:
                    raise ValueError(f"{scene.name}: duplicate imagery")
                seen.add(key)
        scenes[scene.name] = {name: digest(scene / name)
                              for name in ("t1.png", "t2.png", "label.png", "metadata.json")}
    if not scenes:
        raise ValueError("No labeled scenes")
    return scenes


def counts(label, mask):
    if label.shape != mask.shape:
        raise ValueError("Mask dimensions differ")
    valid, lost, added = label != 255, label == 1, label == 2
    change = lost | added
    pred = (mask == 255) & valid
    return {key: int(pixels.sum()) for key, pixels in {
        "tp": pred & change, "fp": pred & ~change, "fn": ~pred & change,
        "loss_hits": pred & lost, "loss_pixels": lost, "valid": valid, "excluded": ~valid
    }.items()}


def metrics(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    def ratio(a, b):
        return a / b if b else None
    return {**c, "F1": ratio(2*tp, 2*tp+fp+fn), "IoU": ratio(tp, tp+fp+fn),
            "loss_recall": ratio(c["loss_hits"], c["loss_pixels"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    root = args.root
    path = root / "freeze.json"
    if args.freeze:
        inventory = snapshot(root)
        with path.open("x") as stream:
            json.dump(inventory, stream, sort_keys=True, indent=2)
        print(digest(path))
        return
    frozen = json.loads(path.read_text())
    if frozen != snapshot(root):
        raise ValueError("Frozen scenes changed")
    if {p.stem for p in args.predictions.glob("*.png")} != set(frozen):
        raise ValueError("Exactly one PNG prediction per frozen scene required")
    rows = {}
    for name in frozen:
        label = read_mask(root / name / "label.png", (0, 1, 2, 255))
        mask = read_mask(args.predictions / (name + ".png"), (0, 255))
        rows[name] = counts(label, mask)
    total = {k: sum(c[k] for c in rows.values()) for k in next(iter(rows.values()))}
    print(json.dumps({"freeze_sha256": digest(path), "global": metrics(total),
                      "per_scene": {n: metrics(c) for n, c in rows.items()}}, indent=2))


if __name__ == "__main__":
    main()
