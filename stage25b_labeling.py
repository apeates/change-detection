"""CLI compatibility shim for change_detection.scenes.labeling."""

from change_detection.scenes.labeling import *  # noqa: F401,F403
from change_detection.scenes.labeling import main


if __name__ == "__main__":
    raise SystemExit(main())
