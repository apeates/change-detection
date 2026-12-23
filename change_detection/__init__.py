"""Core package for Building Change Detection.

Keep this top-level package lightweight: never import torch, matplotlib,
fastapi, streamlit, or rasterio here.
"""

from change_detection.paths import REPO_ROOT

__all__ = ["REPO_ROOT"]
