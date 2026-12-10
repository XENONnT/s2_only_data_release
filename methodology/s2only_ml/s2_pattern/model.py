"""Keras model of the S2 top-array pattern (Sec. III, Fig. 6, Eqs. 10-13).

For an S2 at ``xy`` with observed PE ``k`` on the 253 top PMTs:

1. repeat ``xy`` once per active PMT and compute 12 geometric features
   (:class:`PMTGeometryFeatures`);
2. a 1x1 convolution stack (96, 48, 24, 12, 1 channels) gives a correction
   ``r_i`` in (0, 1) per PMT;
3. multiply by a trainable per-PMT weight ``w_i`` and by the simulated
   optical map ``m_i^sim(xy)``, and normalise over the active PMTs (Eq. 10);
4. compare ``lam_i = A * fraction_i`` with ``k_i`` through Eq. (11), where
   ``A`` is the summed PE of the active PMTs.

The model output is the per-event loss term; :func:`likelihood_model` also
returns chi2_pat / N_top and :func:`fraction_model` the light fractions.
Layers and weights are in the order of the processing models, so their
weights load unchanged; the names follow the SR1 model (the SR0 model calls
the map layer ``MC``).
"""

import math

import numpy as np
import tensorflow as tf
import keras

from ..constants import (
    N_TOP_PMTS,
    PATTERN_DPE_VARIANCE,
    PATTERN_SIGMA_SCALE,
    PATTERN_VARIANCE_FLOOR,
    TPC_RADIUS_CM,
)

CONV_CHANNELS = (96, 48, 24, 12)


def _norm_angle(theta):
    return ((theta + np.pi) % (2 * np.pi)) - np.pi


def _sym_angle(theta):
    """Fold an angle onto [-pi/2, pi/2] by reflection, so that s(theta) = s(pi - theta)."""
    lower = -tf.abs(_norm_angle(np.pi + theta))
    upper = tf.abs(_norm_angle(np.pi - theta))
    return tf.clip_by_value(_norm_angle(theta), lower, upper)


class PMTGeometryFeatures(keras.layers.Layer):
    """[batch, n_pmts, 2] repeated S2 positions -> [batch, n_pmts, 12] features.

    With R the TPC radius, ``(x, y)`` the S2 and ``(x_i, y_i)`` PMT ``i`` (cm):

    0. ``d_i = |(x - x_i, y - y_i)| / R``
    1. ``s(phi_i) sqrt(d_i)``: ``phi_i`` is the angle of ``(x - x_i, y - y_i)``
       minus the PMT azimuth, plus pi/2, and ``s`` is :func:`_sym_angle`
    2. ``s(phi_i + pi/2) sqrt(d_i)``
    3. ``x' / R`` with ``x' = x cos(a) - y sin(a)``, ``a = -pi/3`` (anode-wire frame)
    4. ``y' / R`` with ``y' = y sin(a) + y cos(a)``
    5. distance from ``x'`` to the nearest multiple of 0.5 cm (anode wires), / R
    6. ``r / R`` and 7. ``1 - r / R`` (distance to the wall)
    8. ``x_i`` and 9. ``y_i`` (cm)
    10, 11. distances to the wires ``sqrt(3) x - y = 26.3 cm`` and ``= -26.3 cm``, / R

    The expressions are those of the processing model, so trained weights apply.
    """

    def __init__(self, pmt_positions, tpc_radius=TPC_RADIUS_CM, **kwargs):
        super().__init__(**kwargs)
        self.pmt_positions = np.asarray(pmt_positions, dtype=np.float32)
        self.tpc_radius = float(tpc_radius)

    def call(self, xy):
        R = self.tpc_radius
        pmt = tf.constant(self.pmt_positions)
        x, y = xy[:, :, 0], xy[:, :, 1]
        r = ((x / R) ** 2 + (y / R) ** 2) ** 0.5

        rel = xy - pmt  # S2 relative to each PMT
        dx, dy = rel[:, :, 0] / R, rel[:, :, 1] / R
        d = (dx**2 + dy**2) ** 0.5
        phi = _norm_angle(tf.atan2(dy, dx) + np.pi / 2 - tf.atan2(pmt[:, 1], pmt[:, 0]))
        pmt_xy = xy * 0 + pmt

        a = -math.pi / 3
        x_rot = x * tf.math.cos(a) - y * tf.math.sin(a)
        y_rot = y * tf.math.sin(a) + y * tf.math.cos(a)
        phase = x_rot - (x_rot // 0.5) * 0.5
        to_anode = tf.minimum(phase, 0.5 - phase) / R

        sqrt3 = tf.math.sqrt(3.0)
        to_wire_1 = tf.abs(sqrt3 * x - y - 26.30) / tf.math.sqrt(1 + sqrt3**2) / R
        to_wire_2 = tf.abs(sqrt3 * x - y + 26.30) / tf.math.sqrt(1 + sqrt3**2) / R

        return tf.stack(
            [d, _sym_angle(phi) * d**0.5, _sym_angle(phi + np.pi / 2) * d**0.5,
             x_rot / R, y_rot / R, to_anode, r, 1 - r,
             pmt_xy[:, :, 0], pmt_xy[:, :, 1], to_wire_1, to_wire_2],
            axis=2,
        )

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], 12)


class PMTWeight(keras.layers.Layer):
    """Trainable per-PMT weight ``w_i`` (weight ``i0``)."""

    def __init__(self, n_pmts, **kwargs):
        super().__init__(**kwargs)
        self.n_pmts = int(n_pmts)

    def build(self, input_shape):
        self.i0 = self.add_weight(shape=(self.n_pmts,), initializer="ones", name="i0")

    def call(self, x):
        return x * self.i0


def knn_interpolate(positions, map_coordinates, map_values, k=4, chunk_size=20000):
    """NumPy version of :class:`SimulatedPattern` without the final normalisation.

    :returns: [n, n_pmts] map values (float32) at the [n, 2] ``positions`` (cm).
    """
    from scipy.spatial import cKDTree

    positions = np.asarray(positions, dtype=np.float64)
    values = np.asarray(map_values, dtype=np.float64)
    tree = cKDTree(np.asarray(map_coordinates, dtype=np.float64))
    out = np.empty((len(positions), values.shape[1]), dtype=np.float32)
    for start in range(0, len(positions), chunk_size):
        dist, nearest = tree.query(positions[start:start + chunk_size], k=k)
        dist, nearest = dist.reshape(-1, k), nearest.reshape(-1, k)
        w = 1.0 / np.clip(dist, 1e-6, None)
        out[start:start + chunk_size] = np.einsum("nk,nkp->np", w, values[nearest]) / w.sum(axis=1, keepdims=True)
    return out


class SimulatedPattern(keras.layers.Layer):
    """Simulated light fractions ``m^sim(xy)``: inverse-distance average of the
    ``k`` nearest grid points of the map, normalised over the PMTs."""

    def __init__(self, map_coordinates, map_values, k=4, **kwargs):
        super().__init__(**kwargs)
        self.map_coordinates = np.asarray(map_coordinates, dtype=np.float32)
        self.map_values = np.asarray(map_values, dtype=np.float32)
        self.k = int(k)

    def call(self, inputs):
        pos = inputs[0]
        csys, vmap = tf.constant(self.map_coordinates), tf.constant(self.map_values)
        dx = tf.reshape(csys[:, 0], (-1, 1)) - pos[:, 0]
        dy = tf.reshape(csys[:, 1], (-1, 1)) - pos[:, 1]
        neg_dist, idx = tf.math.top_k(tf.transpose(-((dx**2 + dy**2) ** 0.5)), self.k)
        w = 1.0 / tf.clip_by_value(-neg_dist, 1e-6, float("inf"))
        vals = tf.transpose(tf.gather(vmap, idx), (2, 0, 1))
        mc = tf.transpose(tf.reduce_sum(vals * w, -1) / tf.reduce_sum(w, -1))
        return mc / tf.reshape(tf.reduce_sum(mc, axis=1), (-1, 1))

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], self.map_values.shape[1])


class Normalize(keras.layers.Layer):
    """Divide by the sum over PMTs, giving light fractions."""

    def call(self, x):
        return x / tf.reshape(tf.reduce_sum(x, axis=-1), (-1, 1))


class AlivePMT(keras.layers.Layer):
    """Keep the active PMTs of the 253-channel top array."""

    def __init__(self, alive_mask, **kwargs):
        super().__init__(**kwargs)
        self.alive_mask = np.asarray(alive_mask, dtype=bool)

    def call(self, inputs):
        return tf.boolean_mask(inputs, tf.constant(self.alive_mask), axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], int(self.alive_mask.sum()))


class PatternLikelihood(keras.layers.Layer):
    """Per-event ``(loss term, chi2_pat / N_top)`` from light fractions and observed PE.

    With ``lam = A * fraction``, ``f(k; lam) = k ln lam - ln Gamma(k + 1) - lam``
    and ``g = c_dpe lam + (sigma_i lam**gamma_i)**2 + 0.1`` (Eq. 11):

    * chi2 = ``-(2 / N_top) sum_i (f(k_i; lam_i) - f(lam_i; lam_i)) lam_i / g_i`` (Eq. 13);
    * loss term = ``sum_i (-log L_i) / N_top``, half the summand of Eq. (12).

    ``sigma_i = 0.1 * sigma`` and ``gamma_i = power`` are trainable per PMT.
    If ``pe_floor`` is set, ``lam`` and ``k`` are clipped from below at that
    value after ``A`` is computed.
    """

    def __init__(self, n_pmts, dpe_variance=PATTERN_DPE_VARIANCE,
                 variance_floor=PATTERN_VARIANCE_FLOOR, pe_floor=None, **kwargs):
        super().__init__(**kwargs)
        self.n_pmts = int(n_pmts)
        self.dpe_variance = float(dpe_variance)
        self.variance_floor = float(variance_floor)
        self.pe_floor = pe_floor

    def build(self, input_shape):
        self.sigma = self.add_weight(shape=(self.n_pmts,), initializer="ones", name="sigma")
        self.power = self.add_weight(shape=(self.n_pmts,), initializer="ones", name="power")

    def call(self, inputs):
        fraction, k = inputs
        lam = fraction * tf.reshape(tf.reduce_sum(k, axis=-1), (-1, 1))
        if self.pe_floor is not None:
            lam = tf.clip_by_value(lam, self.pe_floor, float("inf"))
            k = tf.clip_by_value(k, self.pe_floor, float("inf"))
        log_ratio = (k * tf.math.log(lam) - tf.math.lgamma(k + 1)) - (
            lam * tf.math.log(lam) - tf.math.lgamma(lam + 1)
        )
        g = (
            self.dpe_variance * lam
            + (PATTERN_SIGMA_SCALE * self.sigma * lam**self.power) ** 2
            + self.variance_floor
        )
        neg_log_l = -(log_ratio * lam / g - 0.5 * tf.math.log(2 * math.pi * g))
        chi2 = -2 * log_ratio * lam / g
        return (tf.reduce_sum(neg_log_l, axis=1) / self.n_pmts,
                tf.reduce_sum(chi2, axis=1) / self.n_pmts)

    def compute_output_shape(self, input_shape):
        return ((input_shape[0][0],), (input_shape[0][0],))


def build_model(
    pmt_positions,
    alive_mask,
    map_coordinates,
    map_values,
    tpc_radius=TPC_RADIUS_CM,
    dpe_variance=PATTERN_DPE_VARIANCE,
    pe_floor=None,
    n_neighbors=4,
    conv_channels=CONV_CHANNELS,
):
    """Build the S2 pattern model.

    :param pmt_positions: [n_active, 2] positions (cm) of the active top PMTs.
    :param alive_mask: [253] boolean mask of active top PMTs.
    :param map_coordinates: [n_grid, 2] grid of the simulated optical map (cm).
    :param map_values: [n_grid, n_active] simulated map for the active PMTs.
    :param dpe_variance, pe_floor: see :class:`PatternLikelihood`.
    :param conv_channels: channels of the hidden 1x1 convolutions; a final
        1-channel sigmoid convolution is always added.
    :returns: Keras model with inputs ``{"xx": [B, 2], "yy": [B, 253]}`` and
        the per-event loss term as output.
    """
    alive_mask = np.asarray(alive_mask, dtype=bool)
    n_pmts = int(alive_mask.sum())
    if alive_mask.shape != (N_TOP_PMTS,):
        raise ValueError(f"alive_mask must have {N_TOP_PMTS} entries")
    if np.shape(pmt_positions) != (n_pmts, 2) or np.shape(map_values)[1] != n_pmts:
        raise ValueError("pmt_positions and map_values must cover the active PMTs only")

    input_x = keras.Input(shape=(2,), name="xx", dtype="float32")
    x = keras.layers.RepeatVector(n_pmts, name="repeat_vector")(input_x)
    x = PMTGeometryFeatures(pmt_positions, tpc_radius, name="adv_coord_transform")(x)
    for i, channels in enumerate(conv_channels):
        x = keras.layers.Conv1D(channels, 1, activation="relu", name=f"conv_1d_{i}")(x)
    x = keras.layers.Conv1D(1, 1, activation="sigmoid", name=f"conv_1d_{len(conv_channels)}")(x)
    x = keras.layers.Flatten(name="flatten")(x)
    x = PMTWeight(n_pmts, name="i0")(x)
    mc = SimulatedPattern(map_coordinates, map_values, n_neighbors, name="infermc")([input_x, x])
    x = keras.layers.Multiply(name="multiply")([x, mc])
    x = Normalize(name="normalization_1")(x)

    input_y = keras.Input(shape=(N_TOP_PMTS,), name="yy", dtype="float32")
    y = AlivePMT(alive_mask, name="Kill_dead_pmt")(input_y)
    loss_term, _ = PatternLikelihood(n_pmts, dpe_variance, pe_floor=pe_floor, name="Likelihood")([x, y])
    return keras.Model(inputs={"xx": input_x, "yy": input_y}, outputs=loss_term, name="s2_pattern")


def likelihood_model(model):
    """Model returning ``(loss term, chi2_pat / N_top)`` per event, sharing the weights of ``model``."""
    return keras.Model(model.input, model.get_layer("Likelihood").output)


def fraction_model(model):
    """Model returning the predicted light fractions of the active PMTs."""
    return keras.Model(model.input, model.get_layer("normalization_1").output)
