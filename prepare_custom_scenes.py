"""CLI compatibility shim for change_detection.scenes.prepare_custom_scenes."""

import sys

from change_detection.scenes.prepare_custom_scenes import *  # noqa: F401,F403
from change_detection.scenes.prepare_custom_scenes import main


if __name__ == "__main__":
    sys.exit(main())
