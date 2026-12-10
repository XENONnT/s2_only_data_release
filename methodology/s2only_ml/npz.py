"""File-name helper shared by the save and load functions."""

import os


def npz_path(path):
    """``path`` with ``.npz`` appended if missing (as NumPy does on saving); file objects unchanged."""
    if isinstance(path, (str, os.PathLike)) and not os.fspath(path).endswith(".npz"):
        return os.fspath(path) + ".npz"
    return path
