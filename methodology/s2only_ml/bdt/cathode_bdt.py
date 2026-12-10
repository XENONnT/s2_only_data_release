"""Cathode BDT (Sec. IV C).

Separates simulated signal S2s from the drift region (label 1) from simulated
cathode-electrode events (label 0) with
``(s2_area, s2_range_50p_area, s2_range_90p_area, s2_rise_time)``:

1. preselect 100 < S2 < 1000 PE (> 120 PE for SR2) and -150 < z_naive < 0 cm,
   with ``z_naive`` the depth from the S1-S2 drift time;
2. keep events with odd ``time // 10`` and split each class randomly into
   training and test samples;
3. weight the background flat in S2 area and the signal flat in (S2 area, z_naive)
   for training, and both flat in z_naive for testing;
4. on test events in the signal-like width band (100 <= S2 <= 500 PE), take
   the ROC point of maximum Asimov significance, or the one closest to a
   target signal acceptance.

The split and the classifier use fixed seeds as in the analysis. The
analysis also shuffled the training rows without a seed before fitting;
the row order decides which rows scikit-learn uses for the bin edges and
for the early-stopping validation, so a retrained BDT differs slightly from
the released one.
"""

import numpy as np

from ..constants import CATHODE_BDT_FEATURES, CATHODE_BDT_PARAMS, TPC_LENGTH_CM
from ..selections import in_width_band
from .common import (
    TrainedBDT,
    asimov_threshold,
    bdt_score,
    feature_matrix,
    flat_weights_1d,
    flat_weights_2d,
    roc_threshold_for_acceptance,
    time_parity_mask,
)


def preselection(events, sr):
    """Preselection of both training samples."""
    area = np.asarray(events["s2_area"], dtype=np.float64)
    z = np.asarray(events["z_naive"], dtype=np.float64)
    mask = (area > 100) & (area < 1000) & (z > -150) & (z < 0)
    if sr == "sr2":
        mask &= area > 120
    return mask & np.isfinite(area) & np.isfinite(z)


def train_cathode_bdt(
    signal,
    background,
    sr,
    features=CATHODE_BDT_FEATURES,
    params=None,
    test_size=0.2,
    random_state=42,
    target_acceptance=None,
):
    """Train the cathode BDT.

    :param signal, background: tables with ``features``, ``s2_area``,
        ``s2_range_50p_area``, ``z_naive`` [cm] and ``time`` [ns].
    :param test_size: fraction of each class used for testing; 0.2 as in the
        recorded training run (the library default was 0.3).
    :param random_state: seed of the train/test split.
    :param target_acceptance: if given, take the ROC point closest to this signal
        acceptance in the width band instead of the maximum Asimov significance.
    :returns: :class:`~s2only_ml.bdt.common.TrainedBDT`; acceptance and
        survival are the weighted fractions in the width band.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    params = dict(CATHODE_BDT_PARAMS if params is None else params)
    columns = list(dict.fromkeys([*features, "s2_area", "s2_range_50p_area", "z_naive"]))

    def split(events):
        keep = preselection(events, sr) & time_parity_mask(events["time"], "odd")
        table = {k: np.asarray(events[k], dtype=np.float64)[keep] for k in columns}
        train, test = train_test_split(np.arange(keep.sum()), test_size=test_size, random_state=random_state)
        return {k: v[train] for k, v in table.items()}, {k: v[test] for k, v in table.items()}

    bkg_train, bkg_test = split(background)
    sig_train, sig_test = split(signal)

    # Training: background flat in S2 area, signal flat in (S2 area, z_naive).
    x_train = np.concatenate([feature_matrix(bkg_train, features), feature_matrix(sig_train, features)])
    y_train = np.r_[np.zeros(len(bkg_train["z_naive"])), np.ones(len(sig_train["z_naive"]))]
    w_train = np.r_[
        flat_weights_1d(bkg_train["s2_area"], 100, (100.0, 1000.0)),
        flat_weights_2d(sig_train["s2_area"], sig_train["z_naive"], (30, 30), (100.0, 1000.0), (-150.0, 0.0)),
    ]
    clf = HistGradientBoostingClassifier(**params)
    clf.fit(x_train, y_train, sample_weight=w_train)

    # Threshold: test events in the signal-like width band, each class flat in z_naive.
    test = {k: np.r_[bkg_test[k], sig_test[k]] for k in columns}
    y_test = np.r_[np.zeros(len(bkg_test["z_naive"])), np.ones(len(sig_test["z_naive"]))]
    w_test = np.r_[
        flat_weights_1d(bkg_test["z_naive"], 100, (-TPC_LENGTH_CM, bkg_test["z_naive"].max())),
        flat_weights_1d(sig_test["z_naive"], 100, (-TPC_LENGTH_CM, sig_test["z_naive"].max())),
    ]
    score = clf.predict_proba(feature_matrix(test, features))[:, 1]
    area = test["s2_area"]
    band = in_width_band(area, test["s2_range_50p_area"]) & (area >= 100) & (area <= 500)
    if target_acceptance is None:
        threshold, acc, surv = asimov_threshold(y_test[band], score[band], w_test[band])
    else:
        threshold, acc, surv = roc_threshold_for_acceptance(y_test[band], score[band], target_acceptance, w_test[band])
    return TrainedBDT(
        classifier=clf,
        threshold=threshold,
        features=tuple(features),
        test_auc=float(roc_auc_score(y_test, score)),
        test_signal_acceptance=acc,
        test_background_survival=surv,
    )


def passes_cathode_bdt(classifier, events, threshold, features=CATHODE_BDT_FEATURES):
    """Cathode BDT selection: score above ``threshold``."""
    score, _ = bdt_score(classifier, events, features)
    return score > threshold
