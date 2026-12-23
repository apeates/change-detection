"""Compare the official BIT evaluator with the project's full-image LEVIR path."""

import argparse
from collections import Counter
import importlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from change_detection.data.levir_data import DEFAULT_DATA_ROOT, load_pair, official_samples, split_fingerprint
from change_detection.data.levir_tiles import TILE_SIZE
from change_detection.evaluation.evaluate_bit import checkpoint_hash
from change_detection.evaluation.evaluate_test import write_table
from change_detection.evaluation.evaluate_unet import predict_mask
from change_detection.evaluation.metrics import change_counts, metrics_from_counts

UPSTREAM_REVISION = "adcd7aea6f234586ffffdd4e9959404f96271711"
PUBLISHED_SHA256 = "c159ba76143447f58c9f367ce8126a0014f2e4ba218cdb97cca173952c38cb3b"
VARIANT = "base_transformer_pos_s4_dd8_dedim8"
FIELDS = ("tp", "fp", "fn")


class PublishedBIT(torch.nn.Module):
    """Convert [0, 1] paired RGB and two-class logits for the local predictor."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        first, second = ((date - 0.5) / 0.5 for date in inputs.chunk(2, dim=1))
        logits = self.model(first, second)
        return logits[:, 1:2] - logits[:, :1]


def prepare_chips(split, samples, destination):
    for folder in ("A", "B", "label", "list"):
        (destination / folder).mkdir()
    names = []
    for sample in samples:
        pair = load_pair(split, sample)
        if pair[2].shape != (1024, 1024):
            raise ValueError(f"{sample}: expected 1024×1024 pixels.")
        for y in range(0, 1024, TILE_SIZE):
            for x in range(0, 1024, TILE_SIZE):
                name = f"{Path(sample).stem}__{y}_{x}.png"
                region = np.s_[y:y + TILE_SIZE, x:x + TILE_SIZE]
                for folder, array in zip(("A", "B", "label"), pair, strict=True):
                    pixels = array[region]
                    if pixels.dtype == bool:
                        pixels = pixels.astype(np.uint8) * 255
                    Image.fromarray(pixels).save(destination / folder / name)
                names.append(name)
    (destination / "list/test.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return names


def run(args):
    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION or checkpoint_hash(args.checkpoint) != PUBLISHED_SHA256:
        raise ValueError("Use the verified official BIT revision and published checkpoint.")
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    sys.path.insert(0, str(args.upstream.resolve()))
    # Upstream imports a utility removed from recent torchvision releases.
    importlib.import_module("torchvision")

    compatibility = ModuleType("torchvision.models.utils")
    compatibility.load_state_dict_from_url = torch.hub.load_state_dict_from_url
    sys.modules[compatibility.__name__] = compatibility
    # The upstream namespace directory can otherwise resolve to Hugging Face datasets.
    dataset_package = ModuleType("datasets")
    dataset_package.__path__ = [str(args.upstream.resolve() / "datasets")]
    sys.modules["datasets"] = dataset_package
    try:
        upstream = importlib.import_module("models.evaluator")
    finally:
        del sys.modules[compatibility.__name__]
    dataset_type = importlib.import_module("datasets.CD_dataset").CDDataset
    original_backbone = upstream.models.resnet18

    def backbone(**kwargs):
        # The strict checkpoint load supplies every backbone tensor.
        return original_backbone(**{**kwargs, "pretrained": False})

    class RecordingEvaluator(upstream.CDEvaluator):
        def _update_metric(self):
            score = super()._update_metric()
            predictions = self.G_pred.argmax(dim=1).cpu().numpy().astype(bool)
            references = self.batch["L"].cpu().numpy()[:, 0].astype(bool)
            for name, predicted, reference in zip(self.batch["name"], predictions, references, strict=True):
                upstream_masks[name] = np.packbits(predicted, axis=-1)
                upstream_counts[name] = change_counts(predicted, reference)
            return score

        def _collect_running_batch_states(self):
            self._update_metric()
            if len(upstream_counts) % 256 == 0:
                print(f"Official BIT evaluation · {len(upstream_counts)}/{len(names)} chips", flush=True)

    split = args.data_root / "test"
    samples = official_samples(split)
    if args.smoke:
        samples = samples[:1]
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary, TemporaryDirectory(dir=args.output_dir.parent) as publication:
        work = Path(temporary)
        staged, chips = Path(publication) / "report", work / "chips"
        staged.mkdir()
        chips.mkdir()
        names = prepare_chips(split, samples, chips)
        fingerprint = split_fingerprint(split, samples)
        print(f"Official BIT evaluation · {len(samples)} pairs, {len(names)} chips", flush=True)
        upstream_masks, upstream_counts = {}, {}
        with patch.dict(np.__dict__, {"str": str}):
            dataset = dataset_type(root_dir=str(chips), img_size=TILE_SIZE, split="test",
                                   is_train=False, label_transform="norm")
        loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        config = SimpleNamespace(n_class=2, net_G=VARIANT, gpu_ids=[0] if args.device == "cuda" else [],
                                 checkpoint_dir=str(staged), vis_dir=str(work / "vis"))
        (staged / args.checkpoint.name).symlink_to(args.checkpoint.resolve())
        with patch.object(upstream.models, "resnet18", backbone):
            evaluator = RecordingEvaluator(config, loader)
        legacy_types = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                        np.dtype, type(np.dtype("float64"))]
        with torch.serialization.safe_globals(legacy_types):
            evaluator.eval_models(checkpoint_name=args.checkpoint.name)
        (staged / args.checkpoint.name).unlink()
        official_matrix = evaluator.running_metric.sum.astype(np.int64)
        global_official = dict(zip(FIELDS, map(int, (official_matrix[1, 1], official_matrix[0, 1],
                                                      official_matrix[1, 0])), strict=True))
        if set(upstream_counts) != set(names):
            raise RuntimeError("Official evaluator did not cover the expected chips.")
        model = PublishedBIT(evaluator.net_G).to(args.device).eval()
        rows, total, recorded = [], Counter(), Counter()
        first_difference = None
        different_pixels = 0
        for index, sample in enumerate(samples, 1):
            before, after, reference = load_pair(split, sample)
            predicted = predict_mask(model, before, after, reference, 0.5, args.batch_size, args.device)
            counts = change_counts(predicted, reference)
            official = Counter()
            pair_differences = 0
            for y in range(0, 1024, TILE_SIZE):
                for x in range(0, 1024, TILE_SIZE):
                    name = f"{Path(sample).stem}__{y}_{x}.png"
                    official.update(upstream_counts[name])
                    expected = np.unpackbits(upstream_masks[name], axis=-1, count=TILE_SIZE).astype(bool)
                    local = predicted[y:y + TILE_SIZE, x:x + TILE_SIZE]
                    changed = int(np.count_nonzero(local != expected))
                    if changed and first_difference is None:
                        first_difference = name
                    pair_differences += changed
            total.update(counts)
            recorded.update(official)
            different_pixels += pair_differences
            rows.append({"sample": sample, **{f"official_{k}": official[k] for k in FIELDS},
                         **{f"local_{k}": counts[k] for k in FIELDS}, "different_pixels": pair_differences})
            if index % 16 == 0:
                print(f"Local BIT evaluation · {index}/{len(samples)} pairs", flush=True)
        if dict(recorded) != global_official:
            raise RuntimeError("Per-chip counts disagree with the official confusion matrix.")
        metrics = metrics_from_counts(**global_official)
        report = {"split": "test", "smoke": args.smoke, "pairs": len(samples), "chips": len(names),
                  "revision": revision, "checkpoint_sha256": PUBLISHED_SHA256, "decoded_split_sha256": fingerprint,
                  "device": args.device, "torch_version": str(torch.__version__),
                  "batch_size": args.batch_size, "official": {**global_official, **metrics},
                  "local": {**total, **metrics_from_counts(**total)},
                  "different_pixels": different_pixels, "first_different_chip": first_difference,
                  "published_f1": 0.8931,
                  "paper_delta_pp": None if args.smoke else 100 * (metrics["F1"] - 0.8931)}
        write_table(staged / "per_image.csv", tuple(rows[0]), rows)
        (staged / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        comparison = ("Prova koşusunda makale farkı hesaplanmadı." if args.smoke
                      else f"Makaledeki %89,31 F1'e fark {report['paper_delta_pp']:+.3f} puan.")
        (staged / "report.md").write_text(
            f"# LEVIR-CD BIT çapraz kontrolü\n\n"
            f"{len(samples)} çift ve {len(names)} parça. Resmî F1 {metrics['F1']:.4%}, "
            f"yerel F1 {report['local']['F1']:.4%}. Farklı tahmin pikseli {different_pixels}.\n\n"
            f"{comparison}\n", encoding="utf-8")
        staged.rename(args.output_dir)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    for name in ("upstream", "checkpoint", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.device == "cuda" and not torch.cuda.is_available()):
        parser.error("Use a positive batch size and an available device.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    run(args)


if __name__ == "__main__":
    main()
