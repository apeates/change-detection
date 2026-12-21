"""Reproduce the locked TinyCD baseline on the official validation split only."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from baseline_diff import change_counts, metrics_from_counts
from levir_data import DEFAULT_DATA_ROOT, load_pair, official_samples, split_fingerprint
import tinycd_demo as demo


EXPECTED = {
    "forward": (2499389, 214399, 316879),
    "reverse": (477008, 47929, 2339260),
    "union": (2526311, 249043, 289957),
}


def predict_directions(model, a, b):
    forward = demo.predict_scene(model, a, b)
    reverse = demo.predict_scene(model, b, a)
    return {"forward": forward, "reverse": reverse, "union": forward | reverse}


def main():
    torch.set_num_threads(4)
    root = DEFAULT_DATA_ROOT / "val"
    names = official_samples(root)
    model, _ = demo.load_model()
    report = {"val_sha256": split_fingerprint(root, names), "weights_sha256": demo.CHECKPOINT_SHA256,
              "torch": str(torch.__version__), "numpy": np.__version__, "threshold": demo.THRESHOLD,
              "per_scene": {}, "global": {}}
    for i, name in enumerate(names, 1):
        a, b, label = load_pair(root, name)
        start = perf_counter()
        masks = predict_directions(model, a, b)
        elapsed = perf_counter() - start
        row = {k: change_counts(v, label) for k, v in masks.items()}
        report["per_scene"][name] = {**row, "both_seconds": elapsed}
        if i % 8 == 0:
            print(i, flush=True)
    for key in EXPECTED:
        counts = {k: sum(row[key][k] for row in report["per_scene"].values()) for k in ("tp", "fp", "fn")}
        report["global"][key] = {**counts, **metrics_from_counts(**counts),
                                  "verified": tuple(counts.values()) == EXPECTED[key]}
    print(report["global"])
    dest = Path("runs/stage25/validation_baseline.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    if not all(row["verified"] for row in report["global"].values()):
        raise RuntimeError("Validation baseline drift. Check the data and runtime before training.")


if __name__ == "__main__":
    main()
