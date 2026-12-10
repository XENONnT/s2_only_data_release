"""Boosted decision trees of the S2-only analysis (Secs. II and IV, Appendix A).

* :mod:`.de_bdt` -- delayed-electron classifier using the CNF score
* :mod:`.cathode_bdt` -- cathode-event classifier
* :mod:`.z_regression` -- depth regression for the wall-event fiducialisation (needs LightGBM)
* :mod:`.io` -- trained classifiers as tree arrays

Training needs scikit-learn; loading and applying the released classifiers
needs only NumPy and SciPy.
"""

from .cathode_bdt import passes_cathode_bdt, preselection, train_cathode_bdt
from .common import (
    asimov_threshold,
    bdt_score,
    feature_matrix,
    flat_weights_1d,
    flat_weights_2d,
    roc_threshold_for_acceptance,
    threshold_for_acceptance,
    time_parity_mask,
    TrainedBDT,
)
from .de_bdt import passes_de_bdt, train_de_bdt
from .io import TreeEnsemble, load_classifier, save_classifier, trees_from_sklearn
from .z_regression import (
    apply_radial_correction,
    calibrate_true_depth,
    in_fiducial_volume,
    predict_z,
    regression_inputs,
    regression_target,
    train_z_regressor,
)
