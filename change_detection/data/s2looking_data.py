"""S2Looking ZIP dataset reader (leaf module without evaluation dependencies)."""

from __future__ import annotations

import zipfile
import zlib
from pathlib import PurePosixPath

import numpy as np
from PIL import Image

from change_detection.data import DatasetError


TEST_PAIR_COUNT = 1000
IMAGE_SHAPE = (1024, 1024)
ARCHIVE_ID = "1YAUrUp3QtZ6VMM1nSuqOjveIVO9ADOY1"


class S2LookingSplit:
    """Index the author's PNG files directly inside the ZIP."""

    def __init__(self, archive, split, expected):
        self.archive = archive
        self.entries = {group: {} for group in ("image1", "image2", "label", "label1", "label2")}
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if (entry.is_dir() or len(path.parts) < 3 or path.parts[-3].lower() != split
                    or path.suffix.lower() != ".png" or path.name.startswith(".") or "__MACOSX" in path.parts):
                continue
            group = path.parent.name.lower()
            if group not in self.entries:
                continue
            if path.name in self.entries[group]:
                raise DatasetError(f"Duplicate S2Looking {split} file: {group}/{path.name}.")
            self.entries[group][path.name] = entry

        self.labels = ("label",) if self.entries["label"] else ("label1", "label2")
        groups = ("image1", "image2", *self.labels)
        names = set.union(*(set(self.entries[group]) for group in groups))
        missing = [f"{group}/{name}" for group in groups for name in sorted(names - self.entries[group].keys())]
        if len(names) != expected or missing:
            raise DatasetError(f"Expected {expected} matched S2Looking {split} pairs with binary labels, "
                               f"found {len(names)} names. Missing: {', '.join(missing) or 'none listed'}.")
        self.samples = sorted(names)

    def read_image(self, group, sample, mode):
        entry = self.entries[group][sample]
        try:
            with self.archive.open(entry) as file, Image.open(file) as image:
                pixels = np.array(image.convert(mode))
        except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error) as error:
            raise DatasetError(f"Cannot read S2Looking ZIP member {entry.filename}: {error}") from error
        if pixels.shape[:2] != IMAGE_SHAPE:
            raise DatasetError(f"{group}/{sample}: expected 1024×1024 pixels.")
        return pixels

    def read_mask(self, group, sample):
        if group == "label":
            mask = self.read_image(group, sample, "L")
            if np.any((mask != 0) & (mask != 1) & (mask != 255)):
                raise DatasetError(f"{group}/{sample}: expected binary labels encoded as 0/1 or 0/255.")
            return mask != 0

        # The directional labels can use red or blue foregrounds on black.
        mask = self.read_image(group, sample, "RGB")
        red, green, blue = np.moveaxis(mask, -1, 0)
        gray = (red == green) & (green == blue) & ((green == 0) | (green == 1) | (green == 255))
        red_or_blue = (green == 0) & ((red == 0) | (blue == 0))
        if not np.all(gray | red_or_blue):
            raise DatasetError(f"{group}/{sample}: expected binary grayscale or red/blue directional labels.")
        return mask.any(axis=-1)

    def load_pair(self, sample):
        before = self.read_image("image1", sample, "RGB")
        after = self.read_image("image2", sample, "RGB")
        reference = np.zeros(IMAGE_SHAPE, dtype=bool)
        for group in self.labels:
            reference |= self.read_mask(group, sample)
        return before, after, reference


class S2LookingTest(S2LookingSplit):
    def __init__(self, archive):
        super().__init__(archive, "test", TEST_PAIR_COUNT)
