import numpy as np

import pytest

from s2only_ml.selections import (
    in_roi,
    passes_pattern_cut,
    passes_width_roi,
    pattern_cut_boundary,
    width_band_edges,
)


def test_width_band_values():
    lo, hi = width_band_edges([100.0, 500.0])
    # A exp(B x + C) + D (+1 us on the lower edge)
    np.testing.assert_allclose(lo[0], 0.69431497 * np.exp(-0.753705 + 1.00121866) + 2.63843734 + 1)
    np.testing.assert_allclose(hi[1], 2.42037538 * np.exp(-2.68230365 + 1.20525460) + 11.5905624)
    assert np.all(lo < hi)


def test_width_roi_and_roi():
    lo, hi = width_band_edges(300.0)
    w = np.array([lo - 0.1, (lo + hi) / 2, hi + 0.1]) * 1e3
    np.testing.assert_array_equal(passes_width_roi(np.full(3, 300.0), w), [False, True, False])
    np.testing.assert_array_equal(
        in_roi([150, 150, 600, 150], [100, 70, 100, 100], [np.nan, 1.0, 1.0, 4.0]),
        [True, False, False, False],
    )


def test_pattern_cut():
    assert pattern_cut_boundary(0.0) == pytest.approx(-1.2 + 1.27)
    assert pattern_cut_boundary(1e5) == pytest.approx(1.27)
    np.testing.assert_array_equal(passes_pattern_cut([200, 200, 5e4], [0.1, 2.0, 5.0]), [True, False, True])
