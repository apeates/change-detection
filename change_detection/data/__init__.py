"""Dataset loading and tiling subpackage."""


class DatasetError(ValueError):
    """A dataset file is missing, unreadable, or incompatible with its pair."""


__all__ = ["DatasetError"]
