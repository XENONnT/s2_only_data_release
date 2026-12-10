"""S2-only region of interest, S2 width selection and S2 pattern selection.

The data-quality selections of the analysis are not reproduced here.
"""

import numpy as np

from .constants import (
    PATTERN_CUT_CONSTANT,
    PATTERN_CUT_MAX_AREA_PE,
    PATTERN_CUT_SCALE,
    PATTERN_CUT_SHAPE_PE,
    ROI_CS2_RANGE_PE,
    ROI_MAX_S1_AREA_PE,
    ROI_S2_AREA_RANGE_PE,
    S2_WIDTH_BAND_LOWER,
    S2_WIDTH_BAND_LOWER_OFFSET_US,
    S2_WIDTH_BAND_UPPER,
    S2_WIDTH_MIN_NS,
)


def width_band_edges(area):
    """Lower and upper edges [us] of the signal-like S2 width band at ``area`` [PE]."""
    area = np.asarray(area, dtype=np.float64)
    lo = _exp(area, S2_WIDTH_BAND_LOWER) + S2_WIDTH_BAND_LOWER_OFFSET_US
    hi = _exp(area, S2_WIDTH_BAND_UPPER)
    return lo, hi


def _exp(x, params):
    a, b, c, d = params
    return a * np.exp(b * x + c) + d


def in_width_band(area, w50_ns):
    """``w50`` inside the signal-like band at this S2 area."""
    lo, hi = width_band_edges(area)
    w50_us = np.asarray(w50_ns, dtype=np.float64) / 1e3
    return (w50_us > lo) & (w50_us < hi)


def passes_width_roi(cs2, w50_ns):
    """S2 width ROI selection: inside the band in (cS2, w50) and w50 > 4 us."""
    return in_width_band(cs2, w50_ns) & (np.asarray(w50_ns) > S2_WIDTH_MIN_NS)


def in_roi(s2_area, cs2, s1_area=None):
    """S2-only ROI: 100 < S2 < 500 PE, 80 < cS2 < 500 PE and, if given, no S1 above 3 PE."""
    s2_area, cs2 = np.asarray(s2_area), np.asarray(cs2)
    mask = (s2_area > ROI_S2_AREA_RANGE_PE[0]) & (s2_area < ROI_S2_AREA_RANGE_PE[1])
    mask &= (cs2 > ROI_CS2_RANGE_PE[0]) & (cs2 < ROI_CS2_RANGE_PE[1])
    if s1_area is not None:
        mask &= ~(np.asarray(s1_area) > ROI_MAX_S1_AREA_PE)
    return mask


def pattern_cut_boundary(s2_area):
    """Upper bound on chi2_pat / N_top of the S2 pattern selection (Sec. III, Fig. 9)."""
    s2_area = np.asarray(s2_area, dtype=np.float64)
    return PATTERN_CUT_SCALE * np.exp(-s2_area / PATTERN_CUT_SHAPE_PE) + PATTERN_CUT_CONSTANT


def passes_pattern_cut(s2_area, chi2):
    """S2 pattern selection on the uncorrected S2 area; S2s above 3e4 PE always pass."""
    s2_area = np.asarray(s2_area, dtype=np.float64)
    return (np.asarray(chi2) < pattern_cut_boundary(s2_area)) | (s2_area > PATTERN_CUT_MAX_AREA_PE)
