"""S2 top-array pattern model for accidental-electron mitigation (Sec. III); needs TensorFlow with Keras 3.

The pattern selection on chi2_pat / N_top is in :mod:`s2only_ml.selections`.
"""

from .io import load_model, load_optical_map, save_model, save_optical_map
from .model import build_model, fraction_model, knn_interpolate, likelihood_model
from .train import DEFAULT_SCHEDULE, Stage, initial_pmt_weights, train, train_test_split_ordered
