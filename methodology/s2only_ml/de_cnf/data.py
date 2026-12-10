"""Training samples of the delayed-electron model.

One training *event* is one large S2 and the isolated S2s after it:
``{"c": array[4], "x": array[n, n_col], "n": n, "run_id": int}`` with ``c``
ordered as :data:`~s2only_ml.constants.CNF_CONDITION_FIELDS` and the first 9
columns of ``x`` as :data:`~s2only_ml.constants.CNF_FEATURE_FIELDS`. Raw
samples have two more columns, used only by :func:`clean_events`: the
largest S1 overlapping [S2 start - 2.452 ms, S2 end], as column 9 the S2
start minus that S1's start (-1 if there is none) and as column 10 its area
(NaN if none).

Order of the analysis: :func:`split_by_run_parity`; then per parity
:func:`reject_rate_outliers` (on the raw events), :func:`clean_events` and
:func:`split_by_drift`.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from ..constants import (
    CNF_CONDITION_FIELDS,
    CNF_FEATURE_FIELDS,
    CNF_TRAINING_MIN_ISOLATED_AREA_PE,
    MAX_DRIFT_TIME_NS,
)
from ..histogram import binned_percentile
from ..npz import npz_path

N_FEATURES = len(CNF_FEATURE_FIELDS)


def clean_events(
    events,
    min_isolated_area=CNF_TRAINING_MIN_ISOLATED_AREA_PE,
    max_drift_time_ns=MAX_DRIFT_TIME_NS,
):
    """Keep the isolated S2s used for training and drop the auxiliary columns.

    Keeps isolated S2s with a pattern statistic (not NaN) and an area above
    ``min_isolated_area``; isolated S2s later than ``max_drift_time_ns`` are
    also dropped if their S1 is above 5 PE or more than 1.8 ms earlier. ``x``
    needs the 9 features and the two S1 columns (11 columns). ``n`` is
    updated; the input is not modified.
    """
    cleaned = []
    for event in events:
        x = np.asarray(event["x"])
        if x.ndim != 2 or x.shape[1] != N_FEATURES + 2:
            raise ValueError(f"x needs {N_FEATURES + 2} columns: the {N_FEATURES} features and the two S1 columns")
        late = x[:, 0] > max_drift_time_ns
        mask = ~np.isnan(x[:, 8]) & (x[:, 1] > min_isolated_area)
        mask &= ~(x[:, 10] > 5) | ~late
        mask &= ~(x[:, 9] > 1.8e6) | ~late
        new = dict(event)
        new["x"] = x[mask][:, :N_FEATURES]
        new["n"] = int(mask.sum())
        cleaned.append(new)
    return cleaned


def reject_rate_outliers(events, sr):
    """Drop large S2s followed by an anomalously high number of S2s (hot spots).

    Uses ``n`` of each event: apply it to the raw events of one run parity.
    SR0: keep ``n < 60`` and ``n < 0.9e-4 A_p + 5``; SR1, SR2: keep ``n``
    below the 95th percentile of ``n`` in bins of the large-S2 area ``A_p``.
    """
    n = np.array([e["n"] for e in events])
    area = np.array([e["c"][0] for e in events])
    if sr == "sr0":
        keep = (n < 60) & (n < 0.9e-4 * area + 5)
    elif sr in ("sr1", "sr2"):
        centers, p95 = binned_percentile(
            area, n, np.geomspace(1e4, 1e6, 100), np.linspace(0, 150, 50), 95
        )
        keep = n < np.interp(area, centers, p95)
    else:
        raise ValueError(f"Unknown science run {sr!r}")
    return [e for e, k in zip(events, keep) if k]


def split_by_drift(events, drift_threshold_ns):
    """Split each event into the parts before and after ``drift_threshold_ns``.

    Returns ``(events_in, events_out)``. Both lists keep every large S2, so a
    large S2 with no isolated S2 in a region still enters that region's
    Poisson term with ``n = 0``.
    """
    events_in, events_out = [], []
    for event in events:
        x = np.asarray(event["x"])
        mask_in = x[:, 0] <= drift_threshold_ns
        for target, mask in ((events_in, mask_in), (events_out, ~mask_in)):
            part = dict(event)
            part["x"] = x[mask]
            part["n"] = int(mask.sum())
            target.append(part)
    return events_in, events_out


def split_by_run_parity(events):
    """Return ``(odd, even)`` events by the parity of their run number (Sec. II)."""
    odd = [e for e in events if int(e["run_id"]) % 2 == 1]
    even = [e for e in events if int(e["run_id"]) % 2 == 0]
    return odd, even


def standardization(events):
    """``(mean_x, scale_x, mean_c, scale_c)`` as from ``sklearn.preprocessing.StandardScaler``."""
    c = np.stack([e["c"] for e in events]).astype(np.float64)
    x = np.concatenate([e["x"] for e in events]).astype(np.float64)
    return _mean_std(x) + _mean_std(c)


def _mean_std(a):
    std = a.std(axis=0)
    std[std == 0] = 1.0  # same convention as StandardScaler
    return a.mean(axis=0), std


class DEEventDataset(Dataset):
    """Torch dataset over training events; use with :func:`collate_events`."""

    def __init__(self, events):
        self.events = [
            {
                "c": torch.as_tensor(e["c"], dtype=torch.float32),
                "x": torch.as_tensor(e["x"], dtype=torch.float32),
                "n": int(e["n"]),
            }
            for e in events
        ]

    def __len__(self):
        return len(self.events)

    def __getitem__(self, idx):
        return self.events[idx]


def collate_events(batch):
    """Collate to ``(c [B, c_dim], list of x [n_i, x_dim], n [B])``."""
    c = torch.stack([e["c"] for e in batch], dim=0)
    x = [e["x"] for e in batch]
    n = torch.tensor([e["n"] for e in batch], dtype=torch.int64)
    return c, x, n


def save_training_events(path, events):
    """Write events to a compressed ``.npz`` (the format of the released samples).

    Keys: ``c`` [n_large, c_dim], ``n`` [n_large], ``run_id`` [n_large] and
    ``x`` [sum(n), n_col] with the isolated S2s of all large S2s concatenated
    in order.
    """
    x_list = [np.asarray(e["x"], dtype=np.float32) for e in events]
    n_col = x_list[0].shape[1] if x_list else N_FEATURES
    c = [np.asarray(e["c"], dtype=np.float32) for e in events]
    np.savez_compressed(
        npz_path(path),
        c=np.stack(c) if c else np.empty((0, len(CNF_CONDITION_FIELDS)), dtype=np.float32),
        n=np.array([len(x) for x in x_list], dtype=np.int64),
        run_id=np.array([int(e.get("run_id", -1)) for e in events], dtype=np.int64),
        x=np.concatenate(x_list) if x_list else np.empty((0, n_col), dtype=np.float32),
    )


def load_training_events(path):
    """Read events written by :func:`save_training_events`."""
    with np.load(npz_path(path), allow_pickle=False) as data:
        c, n, run_id, x = data["c"], data["n"], data["run_id"], data["x"]
    if n.sum() != len(x):
        raise ValueError(f"{path}: sum(n) = {n.sum()} does not match {len(x)} rows of x")
    bounds = np.concatenate([[0], np.cumsum(n)])
    return [
        {"c": c[i], "x": x[bounds[i] : bounds[i + 1]], "n": int(n[i]), "run_id": int(run_id[i])}
        for i in range(len(n))
    ]
