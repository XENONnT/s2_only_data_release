"""Delayed-electron BDT (Sec. II, Appendix A).

A gradient boosted classifier separates salted simulated signal S2s (label 1)
from salted CNF-simulated delayed electrons (label 0) with
``(s2_area, s2_range_50p_area, s2_range_90p_area, s2_rise_time, s2_cnf_score)``.
Events with odd ``time // 10`` train, the others test. Each class is
weighted to a flat S2 area spectrum in 100 bins over [100, 500] PE (events
outside take the weight of the edge bin). The threshold keeps 90% of the
test signal.

The analysis trained one BDT per science run and run parity (select the
events by ``run_id`` before calling :func:`train_de_bdt`) on events with
S2 < 1000 PE, w50 > 4 us, at most one competing S2, and the quality
selections except the ROI selections in S2, cS2 and width (the S1 veto
stays), the pre-S2-junk and both BDT selections. The threshold uses all
test signal events, not only the ROI.
"""

import numpy as np

from ..constants import DE_BDT_FEATURES, DE_BDT_PARAMS, DE_BDT_TARGET_ACCEPTANCE
from .common import (
    TrainedBDT,
    bdt_score,
    feature_matrix,
    flat_weights_1d,
    threshold_for_acceptance,
    time_parity_mask,
)


def train_de_bdt(
    signal,
    background,
    features=DE_BDT_FEATURES,
    params=None,
    target_acceptance=DE_BDT_TARGET_ACCEPTANCE,
    area_range=(100.0, 500.0),
):
    """Train the DE BDT.

    :param signal, background: tables with the ``features`` and ``time`` [ns].
    :returns: :class:`TrainedBDT` with the classifier and the threshold for
        ``target_acceptance`` on the test signal.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    params = dict(DE_BDT_PARAMS if params is None else params)
    x_sig, x_bkg = feature_matrix(signal, features), feature_matrix(background, features)
    train_sig = time_parity_mask(signal["time"], "odd")
    train_bkg = time_parity_mask(background["time"], "odd")

    w_sig = flat_weights_1d(np.asarray(signal["s2_area"])[train_sig], 100, area_range)
    w_bkg = flat_weights_1d(np.asarray(background["s2_area"])[train_bkg], 100, area_range)
    x_train = np.concatenate([x_bkg[train_bkg], x_sig[train_sig]])
    y_train = np.concatenate([np.zeros(train_bkg.sum()), np.ones(train_sig.sum())])
    weights = np.concatenate([w_bkg, w_sig])

    clf = HistGradientBoostingClassifier(**params)
    clf.fit(x_train, y_train, sample_weight=weights)

    score_sig = clf.predict_proba(x_sig[~train_sig])[:, 1]
    score_bkg = clf.predict_proba(x_bkg[~train_bkg])[:, 1]
    threshold = threshold_for_acceptance(score_sig, target_acceptance)
    labels = np.concatenate([np.zeros(len(score_bkg)), np.ones(len(score_sig))])
    return TrainedBDT(
        classifier=clf,
        threshold=threshold,
        features=tuple(features),
        test_auc=float(roc_auc_score(labels, np.concatenate([score_bkg, score_sig]))),
        test_signal_acceptance=float(np.mean(score_sig > threshold)),
        test_background_survival=float(np.mean(score_bkg > threshold)),
    )


def passes_de_bdt(classifier, events, threshold, features=DE_BDT_FEATURES):
    """DE BDT selection: score above ``threshold``; events with a NaN feature are kept."""
    score, missing = bdt_score(classifier, events, features)
    return (score > threshold) | missing
