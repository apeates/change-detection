import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from change_detection.inference import tinycd as demo
from change_detection.research import tinycd_direction_audit as audit
from change_detection.research.tinycd_direction_audit import predict_directions

try:
    from change_detection.data import tinycd_data as data
    from change_detection.training import train_tinycd as train
except ModuleNotFoundError as error:
    if error.name != "cv2":
        raise
    data = None


def row(epoch, f, r):
    # Integer basis points with a fixed foreground of 10000.
    def counts(n):
        return {"tp": n, "fp": 10000-n, "fn": 10000-n, "F1": n/10000}
    return {"epoch": epoch, "val": counts(f), "reverse": counts(r)}


class TestDirections(unittest.TestCase):
    def test_or_symmetry(self):
        a, b = np.array([True, False, False]), np.array([False, True, False])
        with patch("change_detection.research.tinycd_direction_audit.demo.predict_scene", side_effect=lambda m, x, y: x):
            ab = predict_directions(None, a, b)
            ba = predict_directions(None, b, a)
        np.testing.assert_array_equal(ab["union"], [True, True, False])
        np.testing.assert_array_equal(ab["union"], ba["union"])

    def test_audit_pins_legacy_weights_and_protects_existing_report_on_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "validation_baseline.json"
            original_bytes = b'{"sentinel": "must-stay-intact"}\n'
            dest.write_bytes(original_bytes)

            seen_args = []

            def fake_load(ckpt, sha, expected_epoch=demo.EPOCH):
                seen_args.append((Path(ckpt), sha, expected_epoch))
                return object(), {"epoch": expected_epoch, "sha256": sha, "path": str(ckpt)}

            fake_pair = (
                np.zeros((4, 4, 3), dtype=np.uint8),
                np.zeros((4, 4, 3), dtype=np.uint8),
                np.ones((4, 4), dtype=bool),
            )
            fake_masks = {
                "forward": np.zeros((4, 4), dtype=bool),
                "reverse": np.zeros((4, 4), dtype=bool),
                "union": np.zeros((4, 4), dtype=bool),
            }
            with (
                patch.object(audit, "official_samples", return_value=["val_1.png"]),
                patch.object(audit, "split_fingerprint", return_value="abc123"),
                patch.object(audit, "load_pair", return_value=fake_pair),
                patch.object(audit, "predict_directions", return_value=fake_masks),
                patch.object(demo, "load_verified_model", side_effect=fake_load),
            ):
                with self.assertRaisesRegex(RuntimeError, "Validation baseline drift"):
                    audit.run_audit(root=root, dest=dest)

            # Must pin legacy checkpoint & hash, never default Temporal Swap checkpoint.
            self.assertEqual(len(seen_args), 1)
            self.assertEqual(seen_args[0][0].name, demo.LEGACY_CHECKPOINT_NAME)
            self.assertEqual(seen_args[0][1], demo.LEGACY_CHECKPOINT_SHA256)
            self.assertNotEqual(seen_args[0][1], demo.CHECKPOINT_SHA256)
            # Existing report bytes must stay untouched and no temp file left behind.
            self.assertEqual(dest.read_bytes(), original_bytes)
            self.assertEqual([p.name for p in root.iterdir() if ".tmp." in p.name], [])

    def test_audit_publishes_verified_report_atomically_and_guards_write_error(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "validation_baseline.json"
            original_bytes = b'{"sentinel": "before"}\n'
            dest.write_bytes(original_bytes)

            def fake_load(ckpt, sha, expected_epoch=demo.EPOCH):
                return object(), {"epoch": expected_epoch, "sha256": sha, "path": str(ckpt)}

            # Synthetic 1-scene expected matching counts: tp=2, fp=1, fn=1 for all directions
            label = np.array([[True, True], [True, False]], dtype=bool)
            pred = np.array([[True, True], [False, True]], dtype=bool)
            fake_pair = (np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2, 3), dtype=np.uint8), label)
            fake_masks = {"forward": pred, "reverse": pred, "union": pred}
            synthetic_expected = {"forward": (2, 1, 1), "reverse": (2, 1, 1), "union": (2, 1, 1)}

            # 1) Write failure (OSError on replace) preserves original bytes & cleans temp file.
            with (
                patch.object(audit, "EXPECTED", synthetic_expected),
                patch.object(audit, "official_samples", return_value=["val_1.png"]),
                patch.object(audit, "split_fingerprint", return_value="fp123"),
                patch.object(audit, "load_pair", return_value=fake_pair),
                patch.object(audit, "predict_directions", return_value=fake_masks),
                patch.object(demo, "load_verified_model", side_effect=fake_load),
                patch.object(Path, "replace", side_effect=OSError("disk full")),
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    audit.run_audit(root=root, dest=dest)
            self.assertEqual(dest.read_bytes(), original_bytes)
            self.assertEqual([p.name for p in root.iterdir() if ".tmp." in p.name], [])

            # 2) Verified run publishes complete JSON with actually-loaded weights SHA-256.
            with (
                patch.object(audit, "EXPECTED", synthetic_expected),
                patch.object(audit, "official_samples", return_value=["val_1.png"]),
                patch.object(audit, "split_fingerprint", return_value="fp123"),
                patch.object(audit, "load_pair", return_value=fake_pair),
                patch.object(audit, "predict_directions", return_value=fake_masks),
                patch.object(demo, "load_verified_model", side_effect=fake_load),
            ):
                report = audit.run_audit(root=root, dest=dest)
            written = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(written["weights_sha256"], demo.LEGACY_CHECKPOINT_SHA256)
            self.assertEqual(written["global"]["forward"]["verified"], True)
            self.assertEqual(report["global"]["union"]["tp"], 2)
            self.assertEqual([p.name for p in root.iterdir() if ".tmp." in p.name], [])

    def test_load_verified_model_loads_legacy_only_when_explicitly_selected(self):
        legacy_path = demo.ARTIFACTS / demo.LEGACY_CHECKPOINT_NAME
        if not legacy_path.is_file():
            self.skipTest("Local legacy checkpoint not present")
        # Default loader must still reject legacy weights.
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            demo.load_model(legacy_path)
        # Explicit legacy verification succeeds and reports exact legacy SHA-256.
        model, metadata = demo.load_verified_model(legacy_path, demo.LEGACY_CHECKPOINT_SHA256)
        self.assertEqual(metadata["sha256"], demo.LEGACY_CHECKPOINT_SHA256)
        self.assertEqual(metadata["epoch"], demo.EPOCH)
        self.assertFalse(model.training)


@unittest.skipIf(data is None, "Install requirements-tinycd.txt for training tests")
class TestTemporal(unittest.TestCase):
    def test_independent_swap_stream(self):
        tile = np.random.default_rng(9).integers(0, 256, (7, 256, 256), dtype=np.uint8)
        tile[6] %= 2
        seen = set()
        for epoch in range(1, 12):
            args = (tile, epoch, "train_1.png", 0, 0)
            old = data.transform(*args)
            new = data.transform(*args, temporal_swap=True)
            seen.add(new["swapped"])
            self.assertEqual(old["id"], new["id"])
            self.assertTrue(torch.equal(old["label"], new["label"]))
            for k, other in (("a","b"), ("b","a")):
                self.assertTrue(torch.equal(new[k], old[other if new["swapped"] else k]))
            self.assertEqual(new["swapped"], data.transform(*args, temporal_swap=True)["swapped"])
        self.assertEqual(seen, {False, True})
        with self.assertRaises(ValueError):
            data.PatchDataset(".", "val", ["val_1.png"], temporal_swap=True)

    def test_full_epoch(self):
        names = [f"train_{i}.png" for i in range(1,446)]
        ds = data.PatchDataset(".", "train", names, 10, temporal_swap=True)
        order = data.epoch_order(len(ds), 10)
        self.assertEqual(len(set(ds.entries[i] for i in order)), 7120)
        self.assertEqual(order, data.epoch_order(len(ds), 10))

    def test_direction_gates(self):
        for f, r, ok in [(8939,8800,False), (8940,8800,True), (8940,8799,False),
                         (9000,8800,True), (9001,8800,False), (9000,9201,False)]:
            self.assertEqual(train.direction_rank(row(1,f,r))[0], ok)
        candidates = [row(1,9201,9000), row(2,8950,8900), row(3,9000,8900),
                      row(4,9000,8900), row(5,8990,8910)]
        self.assertEqual(max(candidates[:4],key=train.direction_rank)["epoch"], 3)
        self.assertEqual(max(candidates,key=train.direction_rank)["epoch"], 5)

    def test_validation_orders(self):
        class First(torch.nn.Module):
            def forward(self, a, b):
                return a
        class Loader(list):
            dataset = [1]
        a = torch.tensor([[[[0.51, 0.50]]]])
        loader = Loader([dict(a=a, b=1-a, label=(a>.5).float(), scene=["val_1.png"])])
        with patch.object(train, "gpu_start"), patch.object(train, "gpu_end", return_value={}):
            args = First(), torch.nn.BCELoss(), loader, "cpu"
            self.assertEqual(train.validate(*args)["F1"], 1)
            self.assertEqual(train.validate(*args, reverse=True)["F1"], 0)
            self.assertTrue(torch.equal(loader[0]["a"], a))

    def test_checkpoint_preserves_eligible_winner(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("epochs", "checkpoints"):
                (root / name).mkdir()
            pointer, history = None, []
            for r in (row(1,9300,9000),row(2,8950,8900),row(3,9400,9100)):
                history.append(r)
                pointer = train.save_verified_checkpoint(root,root,{"epoch": r["epoch"]},history,pointer)
                self.assertEqual(pointer["best"]["eligible"], len(history)>1)
            self.assertEqual(pointer["best"]["epoch"], 2)
            self.assertEqual(pointer["latest"]["epoch"], 3)
            train.verified_checkpoint_path(root, pointer["best"])


class TestExternalMasks(unittest.TestCase):
    def test_added_is_change_and_ignore_is_excluded(self):
        from change_detection.scenes.tinycd_loss_masks import metrics, counts
        scores = metrics(counts(np.array([0, 1, 1, 2, 255]), np.array([0, 0, 255, 255, 255])))
        self.assertEqual(scores["loss_recall"], 0.5)
        self.assertEqual(scores["F1"], 0.8)
        self.assertEqual(scores["fp"], 0)
        self.assertEqual(scores["valid"], 4)
        self.assertIsNone(metrics(counts(np.zeros(2), np.zeros(2)))["F1"])

    def test_freeze_rejects_unreviewed_and_changed_files(self):
        from change_detection.scenes.tinycd_loss_masks import snapshot
        from PIL import Image
        import json
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "a"
            scene.mkdir()
            for i in (1,2):
                Image.new("RGB", (64,64), (i,0,0)).save(scene / f"t{i}.png")
            Image.new("L", (64,64), 1).save(scene / "label.png")
            meta = dict(source="synthetic", license="test", bbox=[1,2,3,4],
                        t1_date="2010", t2_date="2014", alignment="ok", reviewer="unit", group="a")
            path = scene / "metadata.json"
            path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                snapshot(root)
            path.write_text(json.dumps(dict(meta, reviewed=True)))
            frozen = snapshot(root)
            Image.new("L", (64,64), 2).save(scene / "label.png")
            self.assertNotEqual(frozen, snapshot(root))


class TestPortableNotebook(unittest.TestCase):
    def test_colab_review_and_mock_launch(self):
        import json
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/train_tinycd_stage25_colab.ipynb").read_text())
        with TemporaryDirectory() as tmp:
            ns = {}
            exec(notebook["cells"][1]["source"], ns)
            self.assertEqual(ns["MODE"], "review")
            ns.update(WORK=Path(tmp), DRIVE_RUNS=Path(tmp)/"stage25")
            exec(notebook["cells"][2]["source"], ns)
            sources = json.loads(ns["SOURCE_JSON"])
            self.assertGreater(len(sources), 0)
            for name, source in sources.items():
                if name.endswith(".py"):
                    compile(source, name, "exec")
                else:
                    self.assertEqual((root / name).read_text(), source)
            for mode in ("pilot", "continue"):
                run = Mock(side_effect=[75, 0] if mode == "pilot" else [0])
                ns.update(MODE=mode, RUN_ID="trial", install_runtime=Mock(),
                          local_train_val=Mock(return_value=Path(tmp)), run_process=run)
                with patch.dict(sys.modules, {"google.colab": SimpleNamespace(drive=Mock())}), \
                     patch("subprocess.check_output", return_value="Tesla T4"):
                    ns["main"]()
                self.assertEqual(run.call_count, 2 if mode == "pilot" else 1)
                for call in run.call_args_list:
                    cmd = call.args[0]
                    self.assertIn("--temporal-swap", cmd)
                    self.assertEqual(cmd[cmd.index("--mode")+1], mode)
                    self.assertEqual(Path(cmd[-1]), Path(tmp)/"stage25/trial/tinycd-training")
