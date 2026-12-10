import numpy as np
import pytest

from s2only_ml.background import (
    ae_normalization,
    ae_shape_region,
    ae_sideband,
    de_normalization,
    de_sideband,
)


def test_de_normalization():
    ratio, rel = de_normalization(25, 1000)
    assert ratio == pytest.approx(0.025)
    assert rel == pytest.approx(0.2)
    assert de_normalization(0, 10)[1] == pytest.approx(1 / np.sqrt(1.14))
    with pytest.raises(ValueError):
        de_normalization(3, 0)


def test_ae_normalization():
    ratio, rel = ae_normalization(40, 10, 300, sigma_de_sideband=2.0)
    assert ratio == pytest.approx(0.1)
    var = 40 / 300**2 + 4 / 300**2 + (30 / 300**2) ** 2 * 300
    assert rel == pytest.approx(np.sqrt(var) / 0.1)
    assert ae_normalization(5, 1, 0) == (0.0, 0.0)


def test_regions():
    cs2 = np.array([300, 300, 300, 100])
    w50 = np.array([30e3, 30e3, 10e3, 30e3])
    roi = np.array([False, True, False, False])
    bdt = np.array([False, False, False, False])
    np.testing.assert_array_equal(de_sideband(cs2, w50, roi, bdt), [True, False, False, False])
    np.testing.assert_array_equal(ae_sideband(cs2, w50, roi, se_gain=29.43),
                                  [False, False, False, True])
    np.testing.assert_array_equal(
        ae_shape_region([100, 100, 200], [0.6, 0.9, 0.6], [False, False, False], 29.43),
        [True, False, False],
    )


def test_se_bounds_include_half_se_margin():
    from s2only_ml.constants import SE_GAIN_PE

    g = SE_GAIN_PE["sr1"]
    w = np.array([30e3, 30e3])
    roi = np.array([False, False])
    np.testing.assert_array_equal(ae_sideband([4.4 * g, 4.6 * g], w, roi, g), [True, False])
    np.testing.assert_array_equal(
        ae_shape_region([6.4 * g, 6.6 * g], [0.6, 0.6], [False, False], g), [True, False]
    )


def test_cathode_sideband():
    from s2only_ml.background import cathode_sideband

    np.testing.assert_array_equal(
        cathode_sideband(
            cs2=[300, 300, 300, 1200, 300],
            w50=[8e3, 8e3, 3e3, 8e3, 8e3],
            w90=[2e4, 2e4, 2e4, 2e4, 3.5e4],
            cathode_bdt_score=[0.1, 0.5, 0.1, 0.1, 0.1],
            sr="sr1",
        ),
        [True, False, False, False, False],
    )


def test_cathode_toy_mc_matches_deterministic_estimate():
    from s2only_ml.background import cathode_counts_toy_mc

    n_obs = np.array([400.0, 300.0, 200.0])
    n_de = np.array([20.0, 10.0, 5.0])
    n_ae = np.array([30.0, 0.0, 0.0])
    frac = np.array([0.5, 0.4, 0.25])
    med, bands, rel = cathode_counts_toy_mc(n_obs, n_de, n_ae, 0.1 * n_de, 0.1 * n_ae, frac,
                                            n_toys=20000)
    np.testing.assert_allclose(med, (n_obs - n_de - n_ae) / frac, rtol=0.02)
    assert np.all(bands["eff_lower_1sigma"] < med) and np.all(med < bands["eff_upper_1sigma"])
    assert 0 < rel < 0.1


def test_events_weights_from_bins():
    from s2only_ml.background import events_weights_from_bins

    v = np.array([1.0, 1.5, 2.5, 2.6, 2.7, 9.0])
    w = events_weights_from_bins([4.0, 6.0], v, bins=[1, 2, 3])
    np.testing.assert_allclose(w, [2, 2, 2, 2, 2, 2])
    h, _ = np.histogram(v, bins=[1, 2, 3], weights=w)
    np.testing.assert_allclose(h, [4.0, 6.0])
    # different weights per bin; below and above the range take the edge bins
    v = np.array([0.5, 1.2, 1.8, 2.5, 3.5])
    w = events_weights_from_bins([4.0, 3.0], v, bins=[1, 2, 3])
    np.testing.assert_allclose(w, [2, 2, 2, 3, 3])
    np.testing.assert_allclose(events_weights_from_bins([1.0, 5.0], [1.5], bins=[1, 2, 3]), [1.0])


def test_ae_normalization_undefined_uncertainty_warns():
    from s2only_ml.background import ae_normalization

    with pytest.warns(UserWarning, match="not defined"):
        ratio, _ = ae_normalization(10, 10, 300)
    assert ratio == 0
