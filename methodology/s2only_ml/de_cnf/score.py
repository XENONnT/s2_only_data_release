"""CNF score of a candidate S2 (Eq. 6): ``s_CNF = max_p [mu(c_p) p(u | c_p)]`` over the
large S2s ``p`` of the preceding second, with ``mu`` and ``p`` of the delay region of
the candidate relative to ``p``."""

import numpy as np
import torch

from ..constants import (
    CNF_CANDIDATE_MAX_AREA_PE,
    CNF_LARGE_S2_MIN_AREA_PE,
    CNF_TIME_WINDOW_NS,
)

SCORE_FIELDS = (
    ("s2_cnf_score", np.float64),
    ("s2_cnf_nearest_dt", np.float64),
    ("s2_cnf_nearest_s2_area", np.float64),
    ("s2_cnf_nearest_dr", np.float64),
)


def cnf_scores(
    model,
    candidates,
    large_s2s,
    pi_rate,
    window_ns=CNF_TIME_WINDOW_NS,
    min_large_area=CNF_LARGE_S2_MIN_AREA_PE,
    max_candidate_area=CNF_CANDIDATE_MAX_AREA_PE,
    batch_size=1000,
):
    """CNF score of each candidate S2.

    :param model: a :class:`~s2only_ml.de_cnf.model.CombinedDEModel` trained on
        runs of the other parity.
    :param candidates: mapping (structured array, DataFrame, dict) of main
        S2s with ``time`` [ns] (the analysis used the S2 centre time) and the
        uncorrected ``area``, ``x``, ``y``, ``range_50p_area``,
        ``range_90p_area``, ``rise_time``, ``area_fraction_top`` and
        ``pattern_chi2``, as in the training.
    :param large_s2s: mapping with ``time``, ``area``, ``x``, ``y`` and
        optionally ``endtime`` of the S2 peaks (peak type 2 only) of the run;
        those of at least ``min_large_area`` are used. A large S2 enters if
        it starts before the candidate time and ends (starts, without
        ``endtime``) less than ``window_ns`` before it.
    :param pi_rate: photoionisation level of the run (4th condition entry).
    :returns: structured array with :data:`SCORE_FIELDS`; the ``nearest`` fields
        describe the large S2 giving the maximum. Candidates of at least
        ``max_candidate_area`` or with a NaN area, and those without a large
        S2 in the window, get 0 (large S2s with a NaN area never enter);
        another NaN candidate feature, w50 below 4 us, or a large S2 in the
        window with a NaN position gives NaN.
    """
    cand = {k: np.asarray(candidates[k], dtype=np.float64) for k in _CANDIDATE_KEYS[1:]}
    cand["time"] = _as_time(candidates["time"])
    big = {k: np.asarray(large_s2s[k], dtype=np.float64) for k in ("area", "x", "y")}
    big["time"] = _as_time(large_s2s["time"])
    big["endtime"] = _as_time(large_s2s["endtime"]) if _has_field(large_s2s, "endtime") else big["time"]
    keep = big["area"] >= min_large_area
    order = np.argsort(big["time"][keep], kind="stable")
    big = {k: v[keep][order] for k, v in big.items()}
    if np.any(np.diff(big["endtime"]) < 0):
        raise ValueError("large S2s must not overlap in time")

    result = np.zeros(len(cand["time"]), dtype=list(SCORE_FIELDS))
    todo = np.nonzero(cand["area"] < max_candidate_area)[0]
    # Large S2s with start < candidate time and end (or start) > candidate time - window,
    # i.e. strax.touching_windows of the analysis.
    window = int(window_ns) if np.issubdtype(cand["time"].dtype, np.integer) else float(window_ns)
    lo = np.searchsorted(big["endtime"], cand["time"][todo] - window, side="right")
    hi = np.searchsorted(big["time"], cand["time"][todo], side="left")

    for start in range(0, len(todo), batch_size):
        idx = todo[start : start + batch_size]
        _score_batch(model, cand, big, pi_rate, idx, lo[start : start + batch_size],
                     hi[start : start + batch_size], result)
    return result


def _as_time(values):
    """Times in ns: integers are kept as int64 so differences stay exact."""
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.integer):
        return values.astype(np.int64)
    return values.astype(np.float64)


def _has_field(table, name):
    names = getattr(getattr(table, "dtype", None), "names", None)
    return name in names if names is not None else name in table


_CANDIDATE_KEYS = (
    "time",
    "area",
    "x",
    "y",
    "range_50p_area",
    "range_90p_area",
    "rise_time",
    "area_fraction_top",
    "pattern_chi2",
)


def _score_batch(model, cand, big, pi_rate, idx, lo, hi, result):
    sizes = hi - lo
    if sizes.sum() == 0:
        return
    pairs_cand = np.repeat(idx, sizes)
    pairs_big = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])

    c = np.stack(
        [big["area"][pairs_big], big["x"][pairs_big], big["y"][pairs_big],
         np.full(len(pairs_big), float(pi_rate))],
        axis=1,
    )
    dt = (cand["time"][pairs_cand] - big["time"][pairs_big]).astype(np.float64)
    x = np.stack([dt] + [cand[k][pairs_cand] for k in _CANDIDATE_KEYS[1:]], axis=1)
    log_score = model.evaluate(
        torch.as_tensor(c, dtype=torch.float32),
        torch.as_tensor(x, dtype=torch.float32),
        combine_rate=True,
    ).numpy()
    score = np.exp(log_score).astype(np.float64)  # float32 exponent, as in the analysis

    offset = 0
    for i, n in zip(idx, sizes):
        if n == 0:
            continue
        s = score[offset : offset + n]
        b = pairs_big[offset : offset + n]
        offset += n
        best = int(np.argmax(s))
        result["s2_cnf_score"][i] = s[best]
        result["s2_cnf_nearest_dt"][i] = dt[offset - n + best]
        result["s2_cnf_nearest_s2_area"][i] = big["area"][b[best]]
        result["s2_cnf_nearest_dr"][i] = np.hypot(
            cand["x"][i] - big["x"][b[best]], cand["y"][i] - big["y"][b[best]]
        )
