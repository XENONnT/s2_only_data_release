"""Training of the S2 pattern model on calibration S2s (Sec. III).

The loss is the model's per-event loss term divided by 10 (with the model's
c_dpe and ``pe_floor``), minimised with Adam in the stages of
:data:`DEFAULT_SCHEDULE`. The per-PMT weights ``i0`` start from the 99th
percentile of the simulated map at the training positions and are trained
only at learning rates <= 1e-4; the likelihood widths (``sigma``,
``power``) are frozen in the first three stages. Schedule and batch size
are those of the Kr training notebook, which used c_dpe = 1.44 in the loss;
the SR0 model was trained on radon data with another recipe (see
``docs/s2_pattern.md``).
"""

from dataclasses import dataclass

import numpy as np
import keras

from ..constants import N_TOP_PMTS
from .model import knn_interpolate


@dataclass
class Stage:
    lr: float
    epochs: int
    train_likelihood: bool
    train_pmt_weight: bool


DEFAULT_SCHEDULE = (
    Stage(1e-2, 20, False, False),
    Stage(5e-3, 15, False, False),
    Stage(5e-4, 15, False, False),
    Stage(1e-3, 10, True, False),
    Stage(5e-4, 15, True, False),
    Stage(1e-4, 10, True, True),
    Stage(1e-4, 5, True, True),
)


def initial_pmt_weights(model, positions):
    """99th percentile over ``positions`` of the (unnormalised) simulated map of each active PMT."""
    layer = model.get_layer("infermc")
    sim = knn_interpolate(positions, layer.map_coordinates, layer.map_values, layer.k)
    return np.percentile(sim, 99, axis=0).astype(np.float32)


def train_test_split_ordered(positions, patterns, train_fraction=2 / 3):
    """The first ``round(train_fraction * n)`` events for training, the rest for testing."""
    n_train = round(train_fraction * len(positions))
    return (positions[:n_train], patterns[:n_train]), (positions[n_train:], patterns[n_train:])


def train(model, positions, patterns, validation=None, schedule=DEFAULT_SCHEDULE,
          batch_size=1024, verbose=1):
    """Train ``model`` (from :func:`~s2only_ml.s2_pattern.model.build_model`) in place.

    The PMT weights ``i0`` are first set by :func:`initial_pmt_weights`, so a
    second call starts them again.

    :param positions: [n, 2] reconstructed S2 positions (cm), inside the TPC radius.
    :param patterns: [n, 253] observed PE per top-array channel.
    :param validation: optional ``(positions, patterns)`` for the test loss.
    :returns: list of Keras ``History.history`` dicts, one per stage.
    """
    positions = np.asarray(positions, dtype=np.float32)
    patterns = np.asarray(patterns, dtype=np.float32)
    if patterns.shape[1] != N_TOP_PMTS:
        raise ValueError(f"patterns must have {N_TOP_PMTS} columns")
    if not (np.isfinite(positions).all() and np.isfinite(patterns).all()):
        raise ValueError("positions and patterns must be finite: remove events with NaN first")
    radius = model.get_layer("adv_coord_transform").tpc_radius
    if np.any(np.hypot(positions[:, 0], positions[:, 1]) >= radius):
        raise ValueError(f"positions must be inside the TPC radius ({radius} cm): remove the others first")
    model.get_layer("i0").set_weights([initial_pmt_weights(model, positions)])

    val = None
    if validation is not None:
        vpos, vpat = (np.asarray(a, dtype=np.float32) for a in validation)
        val = ({"xx": vpos, "yy": vpat}, np.zeros(len(vpos), dtype=np.float32))

    histories = []
    for stage in schedule:
        model.get_layer("Likelihood").trainable = stage.train_likelihood
        model.get_layer("i0").trainable = stage.train_pmt_weight
        model.compile(loss=lambda y_true, y_pred: y_pred / 10.0,
                      optimizer=keras.optimizers.Adam(learning_rate=stage.lr))
        history = model.fit({"xx": positions, "yy": patterns}, np.zeros(len(positions), dtype=np.float32),
                            validation_data=val, epochs=stage.epochs, batch_size=batch_size,
                            verbose=verbose)
        histories.append(history.history)
    return histories
