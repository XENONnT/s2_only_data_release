"""Sideband normalisation of the instrumental backgrounds.

Each background takes its shape from a simulated or control sample and its
rate from a sideband of the science data:

* delayed electrons (Eqs. 7-9): CNF-simulated DEs salted into data; rate from
  a high-width sideband failing the DE BDT;
* accidental electrons (Eqs. 15-16): events failing the pattern selection with
  0.5 < chi2_pat/N_top < 0.8; rate from a high-width sideband minus the DE leakage;
* cathode events (Eq. 17): per cS2 bin, the sideband counts minus the DE
  and AE leakage, divided by the simulated sideband fraction (toy MC).

Samples of the analysis: sideband and shape samples pass all selections but
the S2 width ROI, DE BDT and cathode BDT; the cathode samples also skip the
S2 area and cS2 ROI, and the simulated and S1-tagged cathode samples also the
drift-time, S1-area and pre-S2-junk selections. Simulated samples (signal,
CNF DEs, cathode) enter with even ``time // 10`` only. ``cs2`` is the
corrected S2 area without the electron-lifetime correction.
"""

import warnings

import numpy as np

from ..constants import (
    AE_SHAPE_CHI2_RANGE,
    AE_SHAPE_MAX_N_SE,
    AE_SIDEBAND_MAX_N_SE,
    AE_SIDEBAND_MIN_CS2_PE,
    AE_SIDEBAND_W50_RANGE_NS,
    CATHODE_BDT_THRESHOLD_80PCT,
    CATHODE_SIDEBAND_MAX_CS2_PE,
    CATHODE_SIDEBAND_MAX_W90_NS,
    CATHODE_SIDEBAND_MIN_W50_NS,
    DE_SIDEBAND_CS2_RANGE_PE,
    DE_SIDEBAND_W50_RANGE_NS,
    EMPTY_SIDEBAND_COUNT,
)


# -- regions --------------------------------------------------------------------
def de_sideband(cs2, w50, passes_width_roi, passes_de_bdt):
    """DE-enriched sideband: 200 < cS2 < 500 PE, 23.5 < w50 < 40 us, outside the
    S2 width ROI and failing the DE BDT."""
    cs2, w50 = np.asarray(cs2), np.asarray(w50)
    lo, hi = DE_SIDEBAND_CS2_RANGE_PE
    wlo, whi = DE_SIDEBAND_W50_RANGE_NS
    return (
        (cs2 > lo) & (cs2 < hi) & (w50 > wlo) & (w50 < whi)
        & ~np.asarray(passes_width_roi) & ~np.asarray(passes_de_bdt)
    )


def ae_sideband(cs2, w50, passes_width_roi, se_gain):
    """AE-enriched sideband: 80 PE < cS2 < 4.5 ``se_gain``, 20 < w50 < 45 us, outside the S2 width ROI."""
    cs2, w50 = np.asarray(cs2), np.asarray(w50)
    wlo, whi = AE_SIDEBAND_W50_RANGE_NS
    return (
        (cs2 > AE_SIDEBAND_MIN_CS2_PE) & (cs2 < AE_SIDEBAND_MAX_N_SE * se_gain)
        & (w50 > wlo) & (w50 < whi) & ~np.asarray(passes_width_roi)
    )


def ae_shape_region(cs2, chi2, passes_pattern_cut, se_gain):
    """AE shape sample: cS2 < 6.5 SE, failing the S2 pattern selection, 0.5 < chi2_pat/N_top < 0.8."""
    chi2 = np.asarray(chi2)
    lo, hi = AE_SHAPE_CHI2_RANGE
    return (
        (np.asarray(cs2) < AE_SHAPE_MAX_N_SE * se_gain)
        & ~np.asarray(passes_pattern_cut) & (chi2 > lo) & (chi2 < hi)
    )


def cathode_sideband(cs2, w50, w90, cathode_bdt_score, sr):
    """Cathode-enriched sideband: cathode BDT score below its 80%-acceptance threshold,
    cS2 < 1000 PE, w50 > 4 us and w90 < 30 us."""
    return (
        (np.asarray(cs2) < CATHODE_SIDEBAND_MAX_CS2_PE)
        & (np.asarray(w50) > CATHODE_SIDEBAND_MIN_W50_NS)
        & (np.asarray(w90) < CATHODE_SIDEBAND_MAX_W90_NS)
        & (np.asarray(cathode_bdt_score) < CATHODE_BDT_THRESHOLD_80PCT[sr])
    )


# -- normalisations -----------------------------------------------------------
def de_normalization(n_data_sideband, n_sim_sideband):
    """Weight ``N_data^SB / N_CNF^SB`` of every simulated DE event and its relative
    uncertainty ``1 / sqrt(N_data^SB)`` (with 1.14 for an empty sideband), Eqs. (8)-(9)."""
    if n_sim_sideband <= 0:
        raise ValueError("The simulated DE sample has no events in the sideband")
    ratio = n_data_sideband / n_sim_sideband
    rel_unc = 1.0 / np.sqrt(n_data_sideband if n_data_sideband > 0 else EMPTY_SIDEBAND_COUNT)
    return ratio, rel_unc


def ae_normalization(n_data_sideband, n_de_sideband, n_shape_sideband, sigma_de_sideband=0.0):
    """Weight ``(N_data^SB - N_DE^SB) / N_shape^SB`` of every AE shape event and its
    relative uncertainty (Eq. 16).

    The uncertainty combines the Poisson fluctuations of the data and shape
    sideband counts with ``sigma_de_sideband``, the absolute uncertainty of the
    DE leakage (``N_DE^SB`` times the DE relative uncertainty). ``(0, 0)`` if
    the shape sample has no sideband events. The relative uncertainty is not
    defined (inf, NaN or negative) unless the data exceed the DE leakage in
    the sideband; a warning says so.
    """
    if n_shape_sideband <= 0:
        return 0.0, 0.0
    if n_data_sideband <= n_de_sideband:
        warnings.warn(f"AE sideband: {n_data_sideband} data events but {n_de_sideband} DE events; "
                      "the relative uncertainty is not defined")
    ratio = (n_data_sideband - n_de_sideband) / n_shape_sideband
    var = (
        n_data_sideband / n_shape_sideband**2
        + sigma_de_sideband**2 / n_shape_sideband**2
        + ((n_data_sideband - n_de_sideband) / n_shape_sideband**2) ** 2 * n_shape_sideband
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return ratio, np.sqrt(var) / ratio


CATHODE_TOY_BANDS = {
    "eff_lower_3sigma": 50 - 99.73 / 2,
    "eff_lower_2sigma": 50 - 95.45 / 2,
    "eff_lower_1sigma": 50 - 68.27 / 2,
    "eff_upper_1sigma": 50 + 68.27 / 2,
    "eff_upper_2sigma": 50 + 95.45 / 2,
    "eff_upper_3sigma": 50 + 99.73 / 2,
}


def cathode_counts_toy_mc(
    n_obs_sideband,
    n_de_sideband,
    n_ae_sideband,
    sigma_de,
    sigma_ae,
    sideband_fraction,
    sigma_fraction=0.0,
    n_toys=100_000,
    clip_negative=True,
    rng=None,
):
    """Cathode counts per cS2 bin before the width selections, with toy-MC bands.

    Per toy and bin: ``(Pois(N_obs) - Pois(N_DE) - G(0, sigma_DE) - Pois(N_AE)
    - G(0, sigma_AE)) / G(f, sigma_f)`` (clipped at 0 if ``clip_negative``),
    with ``f = N_sim,SB / N_sim,all`` the simulated sideband fraction (clipped at
    1e-10). In the analysis ``sigma_f = |f_sim - f_data|`` with ``f_data`` from
    S1-tagged cathode events, and ``sigma_DE``, ``sigma_AE`` are the leakage
    counts times their relative uncertainties.

    Eq. (17) follows by weighting the simulated cathode events to
    ``max(median, CATHODE_MIN_BIN_COUNT)`` per bin
    (:func:`events_weights_from_bins`) and applying the width selections.

    :returns: ``(median, bands, rel_total_sigma)``: the per-bin median, a dict
        of per-bin percentiles (keys of :data:`CATHODE_TOY_BANDS`) and the
        standard deviation of the total count over toys divided by its median.
    """
    if rng is None:
        rng = np.random.default_rng(seed=42)
    n_obs = np.asarray(n_obs_sideband, dtype=float)
    n_de = np.asarray(n_de_sideband, dtype=float)
    n_ae = np.asarray(n_ae_sideband, dtype=float)
    nb = n_obs.size
    data_t = rng.poisson(n_obs, size=(n_toys, nb))
    de_t = rng.poisson(n_de, size=(n_toys, nb))
    ae_t = rng.poisson(n_ae, size=(n_toys, nb))
    de_sys = rng.normal(0.0, np.asarray(sigma_de, dtype=float), size=(n_toys, nb))
    ae_sys = rng.normal(0.0, np.asarray(sigma_ae, dtype=float), size=(n_toys, nb))
    frac_t = rng.normal(
        np.asarray(sideband_fraction, dtype=float), np.asarray(sigma_fraction, dtype=float),
        size=(n_toys, nb),
    )
    frac_t = np.clip(frac_t, 1e-10, None)
    counts = (data_t - (de_t + de_sys) - (ae_t + ae_sys)) / frac_t
    if clip_negative:
        counts = np.clip(counts, 0, None)
    median = np.median(counts, axis=0)
    bands = {k: np.percentile(counts, p, axis=0) for k, p in CATHODE_TOY_BANDS.items()}
    totals = counts.sum(axis=1)
    return median, bands, float(np.std(totals) / np.median(totals))


def events_weights_from_bins(bin_counts, values, bins):
    """Per-event weights so that the weighted histogram of ``values`` equals ``bin_counts``.

    Events outside ``bins`` take the weight of the nearest edge bin; bins
    without events give no weight.
    """
    bin_counts = np.asarray(bin_counts, dtype=np.float64)
    n, edges = np.histogram(values, bins=bins)
    if len(bin_counts) != len(n):
        raise ValueError("bin_counts must have one entry per bin")
    w_bin = np.divide(bin_counts, n, out=np.zeros_like(bin_counts), where=n > 0)
    idx = np.clip(np.digitize(values, bins=edges) - 1, 0, len(w_bin) - 1)
    return w_bin[idx]
