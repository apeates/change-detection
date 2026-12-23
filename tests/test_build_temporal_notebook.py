"""Offline unit tests for tools/build_temporal_notebook.py (writes only to temp dir)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from change_detection.paths import REPO_ROOT
from tools.build_temporal_notebook import build, collect_package_bundle, validate_bundle_relpath


def _read_implementation_files() -> tuple[str, ...]:
    source = (REPO_ROOT / "change_detection" / "training" / "train_tinycd.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "IMPLEMENTATION_FILES":
                    return tuple(ast.literal_eval(node.value))
    raise AssertionError("IMPLEMENTATION_FILES not found in train_tinycd.py")


class BuildTemporalNotebookTests(unittest.TestCase):
    def test_collect_package_bundle_matches_implementation_files(self):
        bundle = collect_package_bundle(root=REPO_ROOT)
        self.assertEqual(tuple(sorted(bundle.keys())), tuple(sorted(_read_implementation_files())))
        self.assertIn("change_detection/__init__.py", bundle)
        self.assertIn("change_detection/training/train_tinycd.py", bundle)
        for req in ("requirements-tinycd.txt", "requirements-train.txt", "requirements.txt"):
            self.assertIn(req, bundle)
            self.assertEqual(bundle[req], (REPO_ROOT / req).read_text(encoding="utf-8"))

    def test_validate_bundle_relpath_blocks_traversal(self):
        for bad in (
            "",
            "/etc/passwd",
            "../escape.py",
            "change_detection/../../escape.py",
            "change_detection\\paths.py",
            "C:foo.py",
            "change_detection/./paths.py",
            "change_detection/",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                validate_bundle_relpath(bad)

    def test_build_unpack_compile_and_traversal_rejection_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            out_nb = tmp_root / "generated_stage25.ipynb"
            written_path, digest = build(output_path=out_nb, root=REPO_ROOT)
            self.assertEqual(written_path, out_nb)
            self.assertTrue(out_nb.is_file())

            nb = json.loads(out_nb.read_text(encoding="utf-8"))
            ns: dict = {}
            exec(nb["cells"][1]["source"], ns)
            self.assertEqual(ns["MODE"], "review")
            ns["WORK"] = tmp_root / "work"
            ns["DRIVE_RUNS"] = tmp_root / "stage25"
            exec(nb["cells"][2]["source"], ns)

            self.assertEqual(ns["SOURCE_SHA256"], digest)
            self.assertEqual(
                hashlib.sha256(ns["SOURCE_JSON"].encode("utf-8")).hexdigest(),
                digest,
            )

            # Extract bundle explicitly into a fresh directory and compile every .py file
            extract_dir = tmp_root / "extracted"
            rev = ns["checkout_project"](extract_dir)
            self.assertEqual(rev, f"bundle-{digest}")
            self.assertTrue((extract_dir / "change_detection" / "__init__.py").is_file())
            self.assertTrue((extract_dir / "change_detection" / "training" / "train_tinycd.py").is_file())
            for rel_name in json.loads(ns["SOURCE_JSON"]):
                target = extract_dir / rel_name
                self.assertTrue(target.is_file(), f"Missing extracted file {rel_name}")
                if rel_name.endswith(".py"):
                    compile(target.read_text(encoding="utf-8"), rel_name, "exec")

            # Verify generated _safe_bundle_target blocks path traversal
            for bad in ("../evil.py", "/abs/path.py", "a/../../evil.py", "a\\b.py"):
                with self.assertRaises(ValueError, msg=f"Generated helper should reject {bad!r}"):
                    ns["_safe_bundle_target"](extract_dir, bad)


if __name__ == "__main__":
    unittest.main()
