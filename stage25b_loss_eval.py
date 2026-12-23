"""CLI compatibility shim for change_detection.scenes.stage25b_loss_eval."""

import sys

from change_detection.scenes.stage25b_loss_eval import *  # noqa: F401,F403
from change_detection.scenes.stage25b_loss_eval import main


if __name__ == "__main__":
    sys.exit(main())
