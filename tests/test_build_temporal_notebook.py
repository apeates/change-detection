"""Offline unit tests for tools/build_temporal_notebook.py (writes only to temp dir)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from change_detection.paths import REPO_ROOT
from tools.build_temporal_notebook import (
    DEFAULT_OUTPUT_RELPATH,
    PROTECTED_NOTEBOOK_RELPATHS,
    build,
    collect_package_bundle,
    default_output_path,
    validate_bundle_relpath,
)


def _read_implementation_files() -> tuple[str, ...]:
    source = (REPO_ROOT / "change_detection" / "training" / "train_tinycd.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "IMPLEMENTATION_FILES":
                    return tuple(ast.literal_eval(node.value))
    raise AssertionError("IMPLEMENTATION_FILES not found in train_tinycd.py")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_clean_source_tree(dest: Path) -> None:
    """Copy only the source tree files needed to run the notebook builder in isolation."""
    for rel_dir in ("tools", "change_detection", "notebooks"):
        shutil.copytree(
            REPO_ROOT / rel_dir,
            dest / rel_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for req in ("requirements-tinycd.txt", "requirements-train.txt", "requirements.txt"):
        shutil.copy2(REPO_ROOT / req, dest / req)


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

    def test_default_output_is_under_root_and_gitignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "repo_copy"
            self.assertEqual(
                default_output_path(custom_root),
                custom_root / Path(*DEFAULT_OUTPUT_RELPATH.parts),
            )
        check = subprocess.run(
            ["git", "check-ignore", "-q", DEFAULT_OUTPUT_RELPATH.as_posix()],
            cwd=REPO_ROOT,
            check=False,
        )
        self.assertEqual(check.returncode, 0, "Default notebook output path must be gitignored.")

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

    def test_cli_default_output_without_pythonpath_and_historical_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean_root = Path(tmp) / "clean_repo"
            _copy_clean_source_tree(clean_root)

            before_hashes = {
                rel.as_posix(): _sha256(clean_root / Path(*rel.parts))
                for rel in PROTECTED_NOTEBOOK_RELPATHS
            }
            repo_before_hashes = {
                rel.as_posix(): _sha256(REPO_ROOT / Path(*rel.parts))
                for rel in PROTECTED_NOTEBOOK_RELPATHS
            }

            clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            python_exe = str(Path(sys.executable).resolve())
            expected_out = clean_root / Path(*DEFAULT_OUTPUT_RELPATH.parts)

            # 1) Primary documented CLI: python -m tools.build_temporal_notebook (no PYTHONPATH)
            proc_mod = subprocess.run(
                [python_exe, "-B", "-m", "tools.build_temporal_notebook"],
                cwd=clean_root,
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_mod.returncode, 0, f"stderr={proc_mod.stderr}")
            self.assertTrue(expected_out.is_file())
            out_path_str, digest_mod = proc_mod.stdout.strip().splitlines()[-1].split()
            self.assertEqual(Path(out_path_str).resolve(), expected_out.resolve())

            nb = json.loads(expected_out.read_text(encoding="utf-8"))
            self.assertEqual(len(nb["cells"]), 3)
            ns: dict = {}
            exec(nb["cells"][1]["source"], ns)
            ns["WORK"] = Path(tmp) / "work"
            ns["DRIVE_RUNS"] = Path(tmp) / "stage25"
            exec(nb["cells"][2]["source"], ns)
            self.assertEqual(ns["SOURCE_SHA256"], digest_mod)
            bundled = json.loads(ns["SOURCE_JSON"])
            self.assertIn("change_detection/__init__.py", bundled)
            self.assertIn("change_detection/training/train_tinycd.py", bundled)

            # 2) Legacy direct script invocation: python tools/build_temporal_notebook.py (no PYTHONPATH)
            expected_out.unlink()
            proc_script = subprocess.run(
                [python_exe, "-B", "tools/build_temporal_notebook.py"],
                cwd=clean_root,
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_script.returncode, 0, f"stderr={proc_script.stderr}")
            self.assertTrue(expected_out.is_file())
            _, digest_script = proc_script.stdout.strip().splitlines()[-1].split()
            self.assertEqual(digest_script, digest_mod)

            # 3) Overwriting any tracked historical notebook or source notebook MUST fail cleanly
            for rel in PROTECTED_NOTEBOOK_RELPATHS:
                protected_target = clean_root / Path(*rel.parts)
                with self.assertRaises(ValueError):
                    build(output_path=protected_target, root=clean_root)
                # Also test non-canonical path resolving to the same protected notebook
                non_canonical = clean_root / "artifacts" / ".." / Path(*rel.parts)
                with self.assertRaises(ValueError):
                    build(output_path=non_canonical, root=clean_root)

            # Custom source notebook must also be protected from self-overwrite
            custom_src = Path(tmp) / "custom_template.ipynb"
            shutil.copy2(clean_root / "notebooks" / "train_tinycd_colab.ipynb", custom_src)
            with self.assertRaises(ValueError):
                build(output_path=custom_src, root=clean_root, source_notebook=custom_src)

            # CLI refusal returns non-zero with clear message
            proc_refuse = subprocess.run(
                [
                    python_exe,
                    "-B",
                    "-m",
                    "tools.build_temporal_notebook",
                    "--output",
                    "notebooks/train_tinycd_stage25_colab.ipynb",
                ],
                cwd=clean_root,
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_refuse.returncode, 0)
            self.assertIn("Refusing to overwrite", proc_refuse.stderr)

            # All historical notebooks remain byte-identical in both clean_root and REPO_ROOT
            for rel in PROTECTED_NOTEBOOK_RELPATHS:
                self.assertEqual(
                    _sha256(clean_root / Path(*rel.parts)),
                    before_hashes[rel.as_posix()],
                )
                self.assertEqual(
                    _sha256(REPO_ROOT / Path(*rel.parts)),
                    repo_before_hashes[rel.as_posix()],
                )


if __name__ == "__main__":
    unittest.main()
