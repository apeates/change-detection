"""Canonical repository-relative paths shared across packages and scripts."""

from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = REPO_ROOT / "data"
LEVIR_DATA_ROOT = DATA_ROOT / "levir-cd"
NAIP_ANNOTATIONS_ROOT = DATA_ROOT / "annotations" / "naip"

RESULTS_ROOT = REPO_ROOT / "results"
TINYCD_RESULTS_ROOT = RESULTS_ROOT / "tinycd"

ARTIFACTS_ROOT = REPO_ROOT / "artifacts"
TINYCD_ARTIFACTS_ROOT = ARTIFACTS_ROOT / "tinycd"
CUSTOM_SCENES_ROOT = ARTIFACTS_ROOT / "custom_scenes"

RUNS_ROOT = REPO_ROOT / "runs"
STAGE25B_LABELS_ROOT = RUNS_ROOT / "stage25" / "labels"
SIAMESE_CHECKPOINT_PATH = RUNS_ROOT / "reference_inputs" / "siamese_best.pt"

OUTPUTS_ROOT = REPO_ROOT / "outputs"
NOTEBOOKS_ROOT = REPO_ROOT / "notebooks"

CUSTOM_SCENES_CONFIG = REPO_ROOT / "custom_scenes.json"
STAGE25B_MANIFEST = REPO_ROOT / "stage25b_loss_eval.json"


def default_custom_scenes_root() -> Path:
    """Return custom scenes directory, honoring CUSTOM_SCENES_ROOT when set."""
    override = os.environ.get("CUSTOM_SCENES_ROOT")
    return Path(override) if override else CUSTOM_SCENES_ROOT


def default_stage25b_labels_root() -> Path:
    """Return Stage 2.5B labels directory, honoring STAGE25B_LABELS_ROOT when set."""
    override = os.environ.get("STAGE25B_LABELS_ROOT")
    return Path(override) if override else STAGE25B_LABELS_ROOT
