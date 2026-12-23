"""Build a self-contained Stage 2.5 Colab notebook bundling the change_detection package."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
DEFAULT_OUTPUT_RELPATH = PurePosixPath("artifacts/notebooks/train_tinycd_stage25_colab.ipynb")
DEFAULT_ENTRYPOINT = "change_detection/training/train_tinycd.py"
DEFAULT_EXTRA_FILES = (
    "requirements-tinycd.txt",
    "requirements-train.txt",
    "requirements.txt",
)
PROTECTED_NOTEBOOK_RELPATHS = (
    PurePosixPath("notebooks/train_tinycd_colab.ipynb"),
    PurePosixPath("notebooks/train_tinycd_stage25_colab.ipynb"),
    PurePosixPath("notebooks/evaluate_tinycd_final_colab.ipynb"),
    PurePosixPath("notebooks/train_unet_colab.ipynb"),
)


def validate_bundle_relpath(name: str) -> PurePosixPath:
    """Validate a canonical POSIX relative path inside the bundle without traversal."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Empty bundle path: {name!r}")
    if "\\" in name or ":" in name or name.startswith("/") or name.endswith("/"):
        raise ValueError(f"Unsafe bundle path: {name!r}")
    rel = PurePosixPath(name)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(f"Traversal or invalid segment in bundle path: {name!r}")
    if rel.as_posix() != name:
        raise ValueError(f"Non-canonical bundle path: {name!r}")
    return rel


def default_output_path(root: Path = ROOT) -> Path:
    """Return the untracked default output path resolved under the given root."""
    return Path(root) / Path(*DEFAULT_OUTPUT_RELPATH.parts)


def _assert_safe_output_target(target: Path, *, root: Path, source_notebook: Path) -> None:
    resolved_target = target.resolve()
    protected: set[Path] = {source_notebook.resolve()}
    for base in (Path(root), ROOT):
        for rel in PROTECTED_NOTEBOOK_RELPATHS:
            protected.add((base / Path(*rel.parts)).resolve())
    if resolved_target in protected:
        raise ValueError(
            f"Refusing to overwrite tracked historical or source notebook: {target}. "
            "Use the default untracked artifacts/notebooks/ output or pass a separate --output path."
        )


def _iter_local_package_imports(source: str, package_prefix: str = "change_detection") -> set[str]:
    tree = ast.parse(source)
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == package_prefix or alias.name.startswith(f"{package_prefix}."):
                    modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == package_prefix or node.module.startswith(f"{package_prefix}."):
                modules.add(node.module)
                for alias in node.names:
                    if alias.name != "*":
                        modules.add(f"{node.module}.{alias.name}")
    return modules


def _resolve_module_relpath(root: Path, module_name: str) -> str | None:
    parts = module_name.split(".")
    py_file = root.joinpath(*parts).with_suffix(".py")
    if py_file.is_file():
        return PurePosixPath(*parts[:-1], f"{parts[-1]}.py").as_posix()
    pkg_init = root.joinpath(*parts, "__init__.py")
    if pkg_init.is_file():
        return PurePosixPath(*parts, "__init__.py").as_posix()
    return None


def _ancestor_inits(root: Path, relpath: str) -> list[str]:
    rel = PurePosixPath(relpath)
    inits: list[str] = []
    for idx in range(1, len(rel.parts)):
        candidate = PurePosixPath(*rel.parts[:idx], "__init__.py")
        if (root / candidate).is_file():
            inits.append(candidate.as_posix())
    return inits


def collect_package_bundle(
    *,
    root: Path = ROOT,
    entrypoint: str = DEFAULT_ENTRYPOINT,
    extra_files: tuple[str, ...] = DEFAULT_EXTRA_FILES,
) -> dict[str, str]:
    """Collect the transitive change_detection package closure plus requirements files."""
    entry_rel = validate_bundle_relpath(entrypoint).as_posix()
    if not (root / entry_rel).is_file():
        raise FileNotFoundError(f"Entrypoint not found: {root / entry_rel}")

    collected: set[str] = set()
    queue: list[str] = [entry_rel]
    while queue:
        current = queue.pop(0)
        if current in collected:
            continue
        validate_bundle_relpath(current)
        path = root / current
        if not path.is_file():
            raise FileNotFoundError(f"Bundle member not found: {path}")
        collected.add(current)
        for init_rel in _ancestor_inits(root, current):
            if init_rel not in collected:
                queue.append(init_rel)
        if current.endswith(".py"):
            source = path.read_text(encoding="utf-8")
            for mod_name in sorted(_iter_local_package_imports(source)):
                resolved = _resolve_module_relpath(root, mod_name)
                if resolved and resolved not in collected:
                    queue.append(resolved)

    for extra in extra_files:
        extra_rel = validate_bundle_relpath(extra).as_posix()
        if not (root / extra_rel).is_file():
            raise FileNotFoundError(f"Extra bundle file not found: {root / extra_rel}")
        collected.add(extra_rel)

    return {
        name: (root / name).read_text(encoding="utf-8")
        for name in sorted(collected)
    }


def build(
    output_path: Path | None = None,
    *,
    root: Path = ROOT,
    source_notebook: Path | None = None,
) -> tuple[Path, str]:
    root_path = Path(root)
    base_notebook_path = (
        Path(source_notebook)
        if source_notebook is not None
        else (root_path / "notebooks" / "train_tinycd_colab.ipynb")
    )
    target = Path(output_path) if output_path is not None else default_output_path(root_path)
    _assert_safe_output_target(target, root=root_path, source_notebook=base_notebook_path)

    notebook = json.loads(base_notebook_path.read_text(encoding="utf-8"))
    intro, settings, runner = notebook["cells"]
    intro["source"] = """# TinyCD · Aşama 2.5 · Görüntü sırası deneyi

Bu defter proje kodunu içerir. Aynı koşuda aynı defteri ve RUN_ID değerini kullan.

1. **review** ile iki kod hücresini çalıştır. Paket kurulmaz, Drive açılmaz, eğitim yapılmaz.
2. Colab T4 seç. **pilot** için benzersiz bir RUN_ID ver ve iki hücreyi yeniden çalıştır.
   **auto** yalnız train ve val arşivlerini indirir. Drive'daki kendi arşivlerin için zip seç.
3. Üç deneme adımından sonra sıfırdan 10 epoch eğitilir. 9. epoch sonrasında yeni süreç açılır.
   Kesinti olursa aynı ayarlarla tekrar çalıştır. Özet, eğriler, checkpoints.json ve resume_probe.json dosyalarını incele.
4. Yalnız devam onayından sonra **continue** ile aynı koşuyu 40 epoch'a tamamla.

Çıktılar MyDrive/change-detection-runs/stage25/RUN_ID/tinycd-training altında.
Her iki doğrulama sırasında eşik p > 0,5. Pilot sonunda demo seçilmez.
"""
    s = settings["source"].replace("stage1", "stage25").replace("tinycd-pilot-01", "swap-01")
    s = s[:s.index("PROJECT_REF =")] + s[s.index("RUN_ID ="):]
    s = s[:s.index("REPO_URL =")] + s[s.index("PYTHON ="):]
    s = s[:s.index("if not re.fullmatch")] + s[s.index("if DATA_SOURCE not"):]
    settings["source"] = s

    sources = collect_package_bundle(root=root_path)
    payload = json.dumps(sources, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    unpack = f'''SOURCE_JSON = {payload!r}
SOURCE_SHA256 = "{digest}"


def _safe_bundle_target(directory, name):
    if not isinstance(name, str) or not name or "\\\\" in name or ":" in name or name.startswith("/") or name.endswith("/"):
        raise ValueError(f"Unsafe bundle path: {{name!r}}")
    rel = PurePosixPath(name)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts) or rel.as_posix() != name:
        raise ValueError(f"Invalid bundle path: {{name!r}}")
    root_resolved = directory.resolve()
    target = (root_resolved / Path(*rel.parts)).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Path traversal blocked: {{name!r}}")
    cur = root_resolved
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink directory blocked: {{name!r}}")
    if target.is_symlink():
        raise ValueError(f"Symlink target blocked: {{name!r}}")
    return target


def checkout_project(directory):
    import json
    if sha256(SOURCE_JSON.encode("utf-8")).hexdigest() != SOURCE_SHA256:
        raise ValueError("Kaynak dosyaların özeti değişti.")
    directory.mkdir(parents=True, exist_ok=True)
    for name, source in json.loads(SOURCE_JSON).items():
        target = _safe_bundle_target(directory, name)
        if name.endswith(".py"):
            compile(source, name, "exec")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.encode("utf-8"))
    if not (directory / "change_detection" / "__init__.py").is_file():
        raise ValueError("Eksik paket başlangıç dosyası: change_detection/__init__.py")
    print("Kaynak SHA-256", SOURCE_SHA256)
    return "bundle-" + SOURCE_SHA256


'''
    r = runner["source"]
    r = r[:r.index("PROJECT_FILES =")] + unpack + r[r.index("def python_env"):]
    r = r.replace("GitHub kaynakları", "Gömülü kaynaklar").replace(
        'str(project / "train_tinycd.py"), "--mode"',
        '"-m", "change_detection.training.train_tinycd", "--temporal-swap", "--mode"',
    )
    assert '"--temporal-swap"' in r
    assert '"change_detection.training.train_tinycd"' in r
    runner["source"] = r
    for cell in (settings, runner):
        cell["outputs"] = []
        cell["execution_count"] = None
        compile(cell["source"], "cell", "exec")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f"{target.stem}.",
            suffix=".tmp.ipynb",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")
            handle.flush()
        tmp_path.replace(target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    print(target, digest)
    return target, digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output notebook path (default: <root>/artifacts/notebooks/train_tinycd_stage25_colab.ipynb).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root to bundle from (defaults to the repo containing this tool).",
    )
    parser.add_argument(
        "--source-notebook",
        type=Path,
        default=None,
        help="Optional base template notebook (default: <root>/notebooks/train_tinycd_colab.ipynb).",
    )
    args = parser.parse_args(argv)
    try:
        build(output_path=args.output, root=args.root, source_notebook=args.source_notebook)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
