"""Reproduce the locked legacy TinyCD baseline on the official validation split only."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from change_detection.data.levir_data import DEFAULT_DATA_ROOT, load_pair, official_samples, split_fingerprint
from change_detection.evaluation.metrics import change_counts, metrics_from_counts
from change_detection.inference import tinycd as demo
from change_detection.paths import RUNS_ROOT


LEGACY_CHECKPOINT_PATH = demo.ARTIFACTS / demo.LEGACY_CHECKPOINT_NAME
LEGACY_CHECKPOINT_SHA256 = demo.LEGACY_CHECKPOINT_SHA256
DEFAULT_REPORT_PATH = RUNS_ROOT / "stage25" / "validation_baseline.json"

EXPECTED = {
    "forward": (2499389, 214399, 316879),
    "reverse": (477008, 47929, 2339260),
    "union": (2526311, 249043, 289957),
}


def predict_directions(model, a, b):
    forward = demo.predict_scene(model, a, b)
    reverse = demo.predict_scene(model, b, a)
    return {"forward": forward, "reverse": reverse, "union": forward | reverse}


def _atomic_write_json(dest: Path, payload: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f"{dest.stem}.",
            suffix=".tmp.json",
            delete=False,
        ) as handle:
            pending = Path(handle.name)
            handle.write(json.dumps(payload, indent=2) + "\n")
            handle.flush()
        pending.replace(dest)
        pending = None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def run_audit(
    root: Path | None = None,
    dest: Path | None = None,
    checkpoint: Path | None = None,
    expected_sha256: str = LEGACY_CHECKPOINT_SHA256,
) -> dict:
    """Audit the locked legacy baseline on validation and publish report atomically only if verified."""
    torch.set_num_threads(4)
    val_root = Path(root) if root is not None else DEFAULT_DATA_ROOT / "val"
    report_dest = Path(dest) if dest is not None else DEFAULT_REPORT_PATH
    ckpt_path = Path(checkpoint) if checkpoint is not None else LEGACY_CHECKPOINT_PATH

    names = official_samples(val_root)
    model, metadata = demo.load_verified_model(
        ckpt_path, expected_sha256, expected_epoch=demo.EPOCH
    )
    report = {
        "val_sha256": split_fingerprint(val_root, names),
        "weights_sha256": metadata["sha256"],
        "weights_path": metadata["path"],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threshold": demo.THRESHOLD,
        "per_scene": {},
        "global": {},
    }
    for i, name in enumerate(names, 1):
        a, b, label = load_pair(val_root, name)
        start = perf_counter()
        masks = predict_directions(model, a, b)
        elapsed = perf_counter() - start
        row = {k: change_counts(v, label) for k, v in masks.items()}
        report["per_scene"][name] = {**row, "both_seconds": elapsed}
        if i % 8 == 0:
            print(i, flush=True)
    for key in EXPECTED:
        counts = {
            k: sum(row[key][k] for row in report["per_scene"].values())
            for k in ("tp", "fp", "fn")
        }
        report["global"][key] = {
            **counts,
            **metrics_from_counts(**counts),
            "verified": tuple(counts.values()) == EXPECTED[key],
        }
    print(report["global"])
    if not all(row["verified"] for row in report["global"].values()):
        raise RuntimeError("Validation baseline drift. Check the data and runtime before training.")
    _atomic_write_json(report_dest, report)
    return report


def main():
    run_audit()


if __name__ == "__main__":
    main()
