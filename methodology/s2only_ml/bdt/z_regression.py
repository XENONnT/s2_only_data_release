"""Depth regression for S2-only events (Sec. IV B).

The S2 width grows with the drift length through diffusion (``w ~ sqrt(-z)``).
A LightGBM regressor trained on waveform-simulated S2s predicts ``-sqrt(-z)``
from ``(s2_area [PE], s2_range_50p_area [us], s2_range_90p_area [us], s2_rise_time [us])``.
The target is the true depth mapped linearly onto the reconstructed
event-level depth ``z`` (field-distortion corrected; equal to ``z_naive`` in
this simulation, :func:`calibrate_true_depth`); the simulation extends
below the cathode and predictions are clipped to ``[-TPC length, 0]``. The
predicted depth enters the field distortion correction of ``(x, y)`` (a
detector map not included here) and then the radial fiducial selection.
"""

import numpy as np

from ..constants import (
    FIDUCIAL_RADIUS_CM,
    TPC_LENGTH_CM,
    Z_CALIBRATION_N_BINS,
    Z_REGRESSION_NUM_BOOST_ROUND,
    Z_REGRESSION_FEATURES,
    Z_REGRESSION_PARAMS,
    Z_REGRESSION_TRUTH_MIN_CM,
)
from ..histogram import binned_percentile

def regression_inputs(events):
    """Model inputs: S2 area in PE, the three widths converted from ns to us.

    float32, as in the processing, so the released model gives the depths of
    the analysis.
    """
    x = np.stack([np.asarray(events[f], dtype=np.float32) for f in Z_REGRESSION_FEATURES], axis=1)
    x[:, 1:] /= np.float32(1e3)
    return x


def calibrate_true_depth(z_truth, z_reco, z_min=Z_REGRESSION_TRUTH_MIN_CM, n_bins=Z_CALIBRATION_N_BINS):
    """Map the simulated true depth onto the scale of the reconstructed depth ``z_reco``.

    In ``n_bins`` bins of ``z_truth`` on ``[z_min, 0]``, the median of
    ``z_reco`` (as the centre of its bin in the same binning; an empty
    ``z_truth`` bin gives the first bin centre), then a straight-line fit of
    these medians against the bin centres, applied to ``z_truth``.

    :param z_reco: reconstructed depth of the simulated events (cm); the
        analysis used the event-level ``z``.
    :returns: ``(z_target, keep, coefficients)``: the calibrated depth, the
        mask ``z_min < z_target <= 0`` of training events, and ``(slope, intercept)``.
    """
    edges = np.linspace(z_min, 0.0, n_bins + 1)
    centers, median = binned_percentile(z_truth, z_reco, edges, edges, 50)
    coefficients = np.polyfit(centers, median, 1)
    z_target = np.polyval(coefficients, np.asarray(z_truth, dtype=np.float64))
    keep = (z_target <= 0) & (z_target > z_min)
    return z_target, keep, coefficients


def regression_target(z):
    """``-sqrt(-z)`` (z in cm, must be <= 0)."""
    z = np.asarray(z, dtype=np.float64)
    if np.any(z > 0):
        raise ValueError("depths must be <= 0; select with the mask of calibrate_true_depth")
    return -np.sqrt(-z)


def train_z_regressor(
    events,
    z_target,
    params=None,
    num_boost_round=Z_REGRESSION_NUM_BOOST_ROUND,
    valid_fraction=0.2,
    random_state=42,
):
    """Train the LightGBM depth regressor.

    :param events: simulated events (waveform fields in ns), already selected
        with the ``keep`` mask of :func:`calibrate_true_depth`.
    :param z_target: their calibrated depth from :func:`calibrate_true_depth` (cm).
    :returns: ``(booster, (x_valid, z_valid))`` with the held-out sample.
    """
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split

    params = dict(Z_REGRESSION_PARAMS if params is None else params)
    x = regression_inputs(events)
    y = regression_target(z_target)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=valid_fraction, random_state=random_state
    )
    train_set = lgb.Dataset(x_train, label=y_train, feature_name=list(Z_REGRESSION_FEATURES))
    valid_set = lgb.Dataset(x_valid, label=y_valid, reference=train_set, feature_name=list(Z_REGRESSION_FEATURES))
    booster = lgb.train(
        params, train_set, num_boost_round, valid_sets=[valid_set], valid_names=["validation"]
    )
    return booster, (x_valid, -(y_valid**2))


def predict_z(booster, events=None, inputs=None, z_min=-TPC_LENGTH_CM):
    """Reconstructed depth in cm, clipped to ``[z_min, 0]``.

    Pass either ``events`` (table with the waveform fields in ns) or
    ``inputs`` already built with :func:`regression_inputs`.
    """
    if inputs is None:
        inputs = regression_inputs(events)
    return np.clip(-booster.predict(inputs) ** 2, z_min, 0.0)


def apply_radial_correction(x, y, delta_r):
    """Scale ``(x, y)`` by ``(r + delta_r) / r`` (0 at r = 0).

    ``delta_r`` is the field distortion correction at ``(x, y, z)`` with the
    predicted ``z``. Returns ``(x_corrected, y_corrected, r_corrected)``,
    ``r_corrected = hypot(x_corrected, y_corrected)``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    r = np.hypot(x, y)
    r_cor = r + np.asarray(delta_r, dtype=np.float64)
    scale = np.divide(r_cor, r, out=np.zeros_like(r_cor), where=r != 0)
    x_cor, y_cor = x * scale, y * scale
    return x_cor, y_cor, np.hypot(x_cor, y_cor)


def in_fiducial_volume(r_corrected, sr):
    """Radial fiducial selection on the field-distortion-corrected radius (cm)."""
    return np.asarray(r_corrected) < FIDUCIAL_RADIUS_CM[sr]
