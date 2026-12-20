"""Infrastructure tests for Stage 2 studio scaffold and isolated dependencies."""

from pathlib import Path
import re
import subprocess
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DOC = REPO_ROOT / "docs" / "studio_design_system.md"
STUDIO_REQS = REPO_ROOT / "requirements-studio.txt"
CUSTOM_REQS = REPO_ROOT / "requirements-custom-scenes.txt"
STUDIO_DEPS = REPO_ROOT / "artifacts" / "studio" / "deps"
STREAMLIT_DEPS = REPO_ROOT / "artifacts" / "tinycd" / "streamlit-deps"
FRONTEND_DIR = REPO_ROOT / "studio" / "frontend"
FRONTEND_DIST = FRONTEND_DIR / "dist"

FORBIDDEN_STYLE_CHARS = ("—", "â", "î", "û", "Â", "Î", "Û")
FORBIDDEN_AI_TERMS = ("claude", "chatgpt", "openai", "gemini", "antigravity", "copilot", "ai_review")


class StudioScaffoldTests(unittest.TestCase):
    def test_design_doc_style_and_required_contracts(self):
        self.assertTrue(DESIGN_DOC.is_file())
        text = DESIGN_DOC.read_text(encoding="utf-8")
        for ch in FORBIDDEN_STYLE_CHARS:
            self.assertNotIn(ch, text, f"Forbidden character {ch!r} in {DESIGN_DOC.name}")
        lowered = text.lower()
        for term in FORBIDDEN_AI_TERMS:
            self.assertNotIn(term, lowered, f"Forbidden term {term!r} in {DESIGN_DOC.name}")
        for required in (
            "#111317",
            "#E8EAEE",
            "#38BDF8",
            "#22C55E",
            "#A855F7",
            "#F97316",
            "width < 1400 px",
            "AbortController",
            "GET /api/scenes",
            "POST /api/scenes/{split}/{scene_id}/predict",
            "POST /api/scenes/{split}/{scene_id}/compare",
        ):
            self.assertIn(required, text)

    def test_pinned_requirements_files_exist(self):
        studio_text = STUDIO_REQS.read_text(encoding="utf-8")
        self.assertRegex(studio_text, re.compile(r"^fastapi==", re.M))
        self.assertRegex(studio_text, re.compile(r"^uvicorn==", re.M))
        self.assertRegex(studio_text, re.compile(r"^httpx==", re.M))

        custom_text = CUSTOM_REQS.read_text(encoding="utf-8")
        self.assertRegex(custom_text, re.compile(r"^rasterio==", re.M))
        self.assertRegex(custom_text, re.compile(r"^certifi==", re.M))

    def test_isolated_studio_and_streamlit_deps_do_not_conflict(self):
        if not STUDIO_DEPS.is_dir():
            self.skipTest("Isolated artifacts/studio/deps not installed locally")
        studio_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import fastapi, uvicorn, httpx; print(fastapi.__version__, uvicorn.__version__)",
            ],
            env={"PYTHONPATH": str(STUDIO_DEPS)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(studio_proc.returncode, 0, studio_proc.stderr)

        if STREAMLIT_DEPS.is_dir():
            st_proc = subprocess.run(
                [sys.executable, "-B", "-c", "import streamlit; print(streamlit.__version__)"],
                env={"PYTHONPATH": str(STREAMLIT_DEPS)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(st_proc.returncode, 0, st_proc.stderr)

    def test_frontend_offline_build_has_local_fonts_and_no_external_urls(self):
        self.assertTrue((FRONTEND_DIR / "package.json").is_file())
        self.assertTrue((FRONTEND_DIR / "src" / "styles" / "tokens.css").is_file())
        if not FRONTEND_DIST.is_dir():
            self.skipTest("studio/frontend/dist not built locally")

        index_html = (FRONTEND_DIST / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("http://", index_html)
        self.assertNotIn("https://", index_html)

        assets = FRONTEND_DIST / "assets"
        css_files = list(assets.glob("*.css"))
        self.assertTrue(css_files, "Expected built CSS asset")
        for css_file in css_files:
            content = css_file.read_text(encoding="utf-8")
            self.assertNotIn("http://", content)
            self.assertNotIn("https://", content)

        woff2_files = list(assets.glob("*.woff2"))
        self.assertGreaterEqual(len(woff2_files), 6, "Expected locally bundled Inter/Source Code Pro woff2 fonts")
        self.assertTrue(any("latin-ext" in f.name for f in woff2_files), "Expected Turkish latin-ext font subset")


if __name__ == "__main__":
    unittest.main()
