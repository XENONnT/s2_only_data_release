"""Helpers shared by the BDT selections: inputs, sample weights, thresholds."""

from dataclasses import dataclass

import numpy as np


@dataclass
class TrainedBDT:
    classifier: object
    threshold: float
    features: tuple
    test_auc: float
    test_signal_acceptance: float
    test_background_survival: float


def feature_matrix(data, features):
    """Stack ``features`` of a structured array / DataFrame / dict into [n, n_features]."""
    return np.stack([np.asarray(data[f], dtype=np.float64) for f in features], axis=1)


def bdt_score(classifier, events, features):
    """Signal-class probability and a mask of rows with a missing (NaN) feature.

    As in the analysis, rows with any missing feature are scored as an
    all-zero feature row.
    """
    x = feature_matrix(events, features)
    missing = np.any(np.isnan(x), axis=1)
    x[missing] = 0.0
    return classifier.predict_proba(x)[:, 1], missing


def time_parity_mask(time, parity="odd"):
    """Pseudo-random event split used for the BDTs: parity of ``time // 10`` (time in ns)."""
    odd = (np.asarray(time, dtype=np.int64) // 10) % 2 == 1
    if parity == "odd":
        return odd
    if parity == "even":
        return ~odd
    raise ValueError("parity must be 'odd' or 'even'")


def flat_weights_1d(values, n_bins=100, value_range=(100.0, 1000.0)):
    """Weights 1 / (entries in the bin) making ``values`` flat in ``value_range``; mean 1.

    Values outside ``value_range`` take the weight of the first or last bin.
    """
    values = np.asarray(values, dtype=np.float64)
    hist, edges = np.histogram(values, bins=n_bins, range=value_range)
    hist = np.maximum(hist, 1)
    idx = np.clip(np.digitize(values, edges, right=False), 1, n_bins) - 1
    weights = 1.0 / hist[idx]
    return weights / weights.mean()


def flat_weights_2d(x, y, n_bins=(30, 30), x_range=(100.0, 1000.0), y_range=(-150.0, 0.0)):
    """Weights making ``(x, y)`` flat; mean 1. Entries with ``x <= x_range[0]`` keep weight 1
    before normalisation, entries outside the ranges otherwise take the nearest bin."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_edges = np.linspace(*x_range, n_bins[0] + 1)
    y_edges = np.linspace(*y_range, n_bins[1] + 1)
    hist, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    hist = np.maximum(hist, 1)
    ix = np.clip(np.digitize(x, x_edges, right=False), 1, n_bins[0]) - 1
    iy = np.clip(np.digitize(y, y_edges, right=False), 1, n_bins[1]) - 1
    weights = np.ones_like(x)
    sel = x > x_range[0]
    weights[sel] = 1.0 / hist[ix[sel], iy[sel]]
    return weights / weights.mean()


def threshold_for_acceptance(signal_scores, acceptance):
    """Score threshold keeping the fraction ``acceptance`` of the signal (score > threshold).

    The analysis interpolated the acceptance on a grid of 10001 thresholds;
    the quantile agrees with it to a few 1e-5.
    """
    return float(np.quantile(np.asarray(signal_scores, dtype=np.float64), 1.0 - acceptance))


def _roc(labels, scores, weights):
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores, sample_weight=weights)
    valid = np.isfinite(thresholds)
    valid[0] = False
    return fpr[valid], tpr[valid], thresholds[valid]


def asimov_threshold(labels, scores, weights=None, min_background=1e-5):
    """ROC point maximising ``sqrt(2 ((s + b) ln(1 + s/b) - s))``.

    ``s`` is the signal acceptance and ``b`` the background survival (floored
    at ``min_background``); ``labels`` are 1 for signal and 0 for background.
    Returns ``(threshold, signal_acceptance, background_survival)``; the
    threshold is a score of the sample, and the two fractions count the
    events at it (score >= threshold), which the selection (score >
    threshold) drops.
    """
    fpr, tpr, thresholds = _roc(labels, scores, weights)
    b = np.maximum(fpr, min_background)
    i = int(np.argmax(np.sqrt(2 * ((tpr + b) * np.log(1 + tpr / b) - tpr))))
    return float(thresholds[i]), float(tpr[i]), float(fpr[i])


def roc_threshold_for_acceptance(labels, scores, acceptance, weights=None):
    """ROC point with the signal acceptance closest to ``acceptance``; same return as :func:`asimov_threshold`."""
    fpr, tpr, thresholds = _roc(labels, scores, weights)
    i = int(np.argmin(np.abs(tpr - acceptance)))
    return float(thresholds[i]), float(tpr[i]), float(fpr[i])
