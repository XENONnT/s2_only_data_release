"""Shared paths: the tests run on the released models and samples."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def released(path):
    """Path of a released file under ``methodology/``; skips the test if it is missing."""
    path = ROOT / path
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} is not available")
    return path


def released_sample(path):
    """A released ``.npz`` sample as a dict of arrays."""
    with np.load(released(path), allow_pickle=False) as data:
        return dict(data)
