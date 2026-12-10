"""Simulate delayed electrons from real large S2s (Sec. II, "Mitigation and modeling").

For every large S2 the combined model draws ``n ~ Poisson(mu(c))`` and then
``n`` isolated-S2 feature vectors. Absolute times are the large-S2 time plus
the sampled delay. In the analysis these peaks were then *salted* into the
reconstructed peaks of the run (replacing its real S2s of 100-1000 PE with
w50 > 4 us), and the peak ambience, event building and event-level
quantities were recomputed with the XENONnT software, outside the scope of
this package.
"""

import numpy as np
import torch

SIMULATED_FIELDS = (
    ("time", np.float64),
    ("delta_t", np.float64),
    ("area", np.float64),
    ("x", np.float64),
    ("y", np.float64),
    ("range_50p_area", np.float64),
    ("range_90p_area", np.float64),
    ("rise_time", np.float64),
    ("area_fraction_top", np.float64),
    ("pattern_chi2", np.float64),
    ("large_s2_area", np.float64),
    ("large_s2_x", np.float64),
    ("large_s2_y", np.float64),
)


def simulate_delayed_electrons(
    model,
    large_s2s,
    pi_rate,
    batch_size=5000,
    area_range=(100.0, 1000.0),
    only_after_drift_threshold=True,
    generator=None,
):
    """Sample isolated S2s following each large S2.

    :param model: a :class:`~s2only_ml.de_cnf.model.CombinedDEModel` trained on
        runs of the opposite parity.
    :param large_s2s: mapping with ``time`` [ns], ``area``, ``x``, ``y`` of the
        large S2s (area above 1e4 PE).
    :param pi_rate: photoionisation level of the run.
    :param area_range: keep simulated S2s with ``area_range[0] <= area < area_range[1]``.
    :param only_after_drift_threshold: keep only S2s later than the model's
        drift split (the default, as in the analysis). Earlier ones are
        removed by the time veto of one (SR0) or two (SR1, SR2) maximum drift
        times after large S2s, so they are not needed for the template.
    :returns: structured array with :data:`SIMULATED_FIELDS`, sorted by time,
        after removing unphysical samples (see :func:`physical_mask`).
    """
    time = np.asarray(large_s2s["time"], dtype=np.float64)
    area = np.asarray(large_s2s["area"], dtype=np.float64)
    xs = np.asarray(large_s2s["x"], dtype=np.float64)
    ys = np.asarray(large_s2s["y"], dtype=np.float64)
    c = torch.as_tensor(
        np.stack([area, xs, ys, np.full(len(time), float(pi_rate))], axis=1),
        dtype=torch.float32,
    )
    samples = model.sample_poisson_signal(c, batch_size=batch_size, generator=generator)
    counts = np.array([len(s) for s in samples])
    result = np.zeros(int(counts.sum()), dtype=list(SIMULATED_FIELDS))
    if len(result) == 0:
        return result

    u = torch.cat(samples).to(torch.float64).numpy()
    parent = np.repeat(np.arange(len(time)), counts)
    result["time"] = time[parent] + u[:, 0]
    for j, field in enumerate(f for f, _ in SIMULATED_FIELDS[1:10]):
        result[field] = u[:, j]
    result["large_s2_area"] = area[parent]
    result["large_s2_x"] = xs[parent]
    result["large_s2_y"] = ys[parent]

    mask = physical_mask(result, area_range)
    if only_after_drift_threshold:
        mask &= result["delta_t"] > model.drift_threshold
    result = result[mask]
    return result[np.argsort(result["time"], kind="stable")]


def physical_mask(sim, area_range=(100.0, 1000.0)):
    """Selection of physically meaningful simulated S2s used in the analysis."""
    mask = np.isfinite(sim["time"]) & (sim["time"] > 0)
    mask &= (sim["range_50p_area"] > 0) & (sim["range_90p_area"] > 0) & (sim["rise_time"] > 0)
    mask &= (sim["area_fraction_top"] > 0) & (sim["area_fraction_top"] < 1)
    mask &= sim["pattern_chi2"] > 0
    mask &= (sim["delta_t"] > 0) & (sim["delta_t"] < 1e9)
    mask &= (sim["area"] >= area_range[0]) & (sim["area"] < area_range[1])
    return mask
