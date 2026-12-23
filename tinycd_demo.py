"""CLI compatibility shim for change_detection.inference.tinycd."""

from change_detection.inference.tinycd import *  # noqa: F401,F403
from change_detection.inference.tinycd import main


if __name__ == "__main__":
    main()
