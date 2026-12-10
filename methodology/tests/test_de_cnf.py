"""Delayed-electron flow on the released SR0 training events and models."""

import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nflows")

from conftest import released  # noqa: E402

from s2only_ml.constants import CNF_DRIFT_SPLIT_NS  # noqa: E402
from s2only_ml.de_cnf import (  # noqa: E402
    CombinedDEModel,
    ConditionalFlowWithRate,
    DEEventDataset,
    Stage,
    batch_loss,
    build_model,
    clean_events,
    cnf_scores,
    collate_events,
    load_legacy_model,
    load_model,
    load_training_events,
    model_config,
    reject_rate_outliers,
    save_model,
    save_training_events,
    simulate_delayed_electrons,
    split_by_drift,
    split_by_run_parity,
    standardization,
    train,
    trimmed_mean,
)
from s2only_ml.histogram import binned_percentile  # noqa: E402

SR = "sr0"
SPLIT = CNF_DRIFT_SPLIT_NS[SR]
N_PER_PARITY = 1000


@pytest.fixture(scope="module")
def raw():
    """The released SR0 training events, as stored (11 columns, before any selection)."""
    return load_training_events(released(f"data/de_cnf/training_events_{SR}.npz"))


@pytest.fixture(scope="module")
def parities(raw):
    """Cleaned events of the first large S2s of odd and of even runs."""
    odd, even = split_by_run_parity(raw)
    return tuple(clean_events(reject_rate_outliers(e, SR))[:N_PER_PARITY] for e in (odd, even))


@pytest.fixture(scope="module")
def events(parities):
    return parities[0] + parities[1]


@pytest.fixture(scope="module")
def released_model():
    """The released SR0 model trained on odd runs."""
    return load_model(released(f"models/de_cnf/de_cnf_{SR}_odd.pt"))


@pytest.fixture(scope="module")
def trained(parities):
    """A short retraining on odd runs, tested on even runs, per drift region."""
    torch.manual_seed(0)
    odd, even = parities
    models = {}
    for region, x0 in (("in", 0.0), ("out", SPLIT)):
        pick = 0 if region == "in" else 1
        train_ev, test_ev = split_by_drift(odd, SPLIT)[pick], split_by_drift(even, SPLIT)[pick]
        model = build_model(train_ev, x0_cut_off=x0, sr=SR)
        hist = train(model, train_ev, test_ev,
                     stages=(Stage("poisson", 1e-2, 10, 10.0), Stage("full", 5e-3, 10, 3.0)),
                     batch_size=128, seed=0, verbose=False)
        models[region] = (model, hist)
    return models


def placed(events, spacing_ns=2_000_000_000):
    """The large S2s of ``events`` placed ``spacing_ns`` apart (the files store
    only delays), and their isolated S2s at the stored delays."""
    t0 = np.arange(len(events), dtype=np.int64) * spacing_ns
    c = np.stack([e["c"] for e in events]).astype(np.float64)
    large = {"time": t0, "area": c[:, 0], "x": c[:, 1], "y": c[:, 2]}
    x = np.concatenate([e["x"] for e in events]).astype(np.float64)
    owner = np.repeat(np.arange(len(events)), [len(e["x"]) for e in events])
    names = ("area", "x", "y", "range_50p_area", "range_90p_area", "rise_time", "area_fraction_top", "pattern_chi2")
    cand = {"time": t0[owner] + np.round(x[:, 0]).astype(np.int64), **{k: x[:, i + 1] for i, k in enumerate(names)}}
    return large, cand, owner


def test_released_sample(raw):
    assert len(raw) == 30786 and sum(e["n"] for e in raw) == 278715
    assert all(e["x"].shape == (e["n"], 11) and e["c"].shape == (4,) for e in raw[:100])
    odd, even = split_by_run_parity(raw)
    assert len(odd) + len(even) == len(raw)
    # Outlier rejection of SR0 (n < 60 and n < 0.9e-4 A + 5) on the raw counts.
    kept = reject_rate_outliers(odd, SR)
    n, area = np.array([e["n"] for e in odd]), np.array([e["c"][0] for e in odd])
    assert len(kept) == np.sum((n < 60) & (n < 0.9e-4 * area + 5)) == 15113


def test_standardization_and_scaling(events):
    mean_x, scale_x, mean_c, scale_c = standardization(events)
    c = np.stack([e["c"] for e in events]).astype(np.float64)
    np.testing.assert_allclose(mean_c, c.mean(0))
    np.testing.assert_allclose(scale_c, c.std(0))
    model = build_model(events, x0_cut_off=0.0, sr=SR)
    x = torch.as_tensor(np.concatenate([e["x"] for e in events[:20]]))
    np.testing.assert_allclose(model.unscale_x_func(model.scale_x_func(x)).numpy(), x.numpy(), rtol=1e-3)


def test_split_by_drift_keeps_all_large_s2s(events):
    ev_in, ev_out = split_by_drift(events, SPLIT)
    assert len(ev_in) == len(ev_out) == len(events)
    assert sum(e["n"] for e in ev_in) + sum(e["n"] for e in ev_out) == sum(e["n"] for e in events)
    assert all((e["x"][:, 0] <= SPLIT).all() for e in ev_in)
    assert all((e["x"][:, 0] > SPLIT).all() for e in ev_out)


def test_clean_events_auxiliary_columns():
    x = np.array(
        [
            # dt, area, x, y, w50, w90, rise, aft, chi2, drift_time, s1_area
            [1e6, 120, 0, 0, 5e3, 1e4, 3e3, 0.7, 0.3, 1e6, 10.0],  # early: kept despite S1
            [3e6, 120, 0, 0, 5e3, 1e4, 3e3, 0.7, 0.3, 1e6, 10.0],  # late with S1 > 5 PE
            [3e6, 120, 0, 0, 5e3, 1e4, 3e3, 0.7, 0.3, 2e6, np.nan],  # late, cathode-like
            [3e6, 120, 0, 0, 5e3, 1e4, 3e3, 0.7, np.nan, np.nan, np.nan],  # no pattern
            [3e6, 50, 0, 0, 5e3, 1e4, 3e3, 0.7, 0.3, np.nan, np.nan],  # too small
            [3e6, 120, 0, 0, 5e3, 1e4, 3e3, 0.7, 0.3, np.nan, np.nan],  # kept
        ]
    )
    out = clean_events([{"c": np.zeros(4), "x": x, "n": 6, "run_id": 1}])[0]
    assert out["n"] == 2 and out["x"].shape == (2, 9)
    np.testing.assert_array_equal(out["x"][:, 0], [1e6, 3e6])
    with pytest.raises(ValueError, match="S1 columns"):
        clean_events([{"c": np.zeros(4), "x": x[:, :9], "n": 6, "run_id": 1}])


def test_raw_events_are_refused(raw):
    with pytest.raises(ValueError, match="cleaned"):
        build_model(raw[:5], x0_cut_off=0.0)


def test_binned_percentile():
    # 38 of 40 entries (exactly 95%) in the first y bin: that bin is the 95th percentile.
    _, p = binned_percentile(np.full(40, 2.0), [0.5] * 38 + [1.5] * 2, [1, 3], [0, 1, 2], 95)
    assert p[0] == 0.5
    # x bins without entries give the first y-bin centre.
    _, p = binned_percentile([1.5], [1.5], [1, 2, 3], [0, 1, 2], 50)
    np.testing.assert_array_equal(p, [1.5, 0.5])


def test_trimmed_mean():
    v = torch.arange(100, dtype=torch.float32)
    assert trimmed_mean(v, 0.0) == pytest.approx(49.5)
    assert trimmed_mean(v, 0.1) == pytest.approx(49.5)
    v[-1] = 1e6
    assert trimmed_mean(v, 0.01) == pytest.approx(np.mean(np.arange(1, 99)))


def test_batch_loss_modes(events, released_model):
    model = released_model.model_indt
    ev_in = split_by_drift(events, SPLIT)[0]
    batch = collate_events([DEEventDataset(ev_in)[i] for i in range(64)])
    full = batch_loss(*batch, model, mode="full")
    pois = batch_loss(*batch, model, mode="poisson")
    flow = batch_loss(*batch, model, mode="flow")
    assert full.shape == ()
    assert full.item() == pytest.approx(pois.item() + flow.item(), rel=1e-5)
    with pytest.raises(ValueError):
        batch_loss(*batch, model, mode="bad")


def test_training_learns_rate(trained, parities):
    even = parities[1]
    for region, (model, hist) in trained.items():
        for stage in ("poisson", "full"):
            loss = hist["test_loss"][hist["stage"] == stage]
            assert loss[-1] < loss[0]
        ev = split_by_drift(even, SPLIT)[0 if region == "in" else 1]
        c = torch.as_tensor(np.stack([e["c"] for e in ev]))
        n = np.array([e["n"] for e in ev])
        assert model.rate(c).sum().item() == pytest.approx(n.sum(), rel=0.25)


def test_released_model_predicts_the_other_parity(released_model, parities):
    """The model trained on odd runs predicts the number of isolated S2s of even runs.

    Out of drift, where most large S2s have no isolated S2, the 1% trimmed
    mean of the Poisson term drops the large S2s with the most S2s, and the
    rate is lower than observed (about 0.7 on the whole sample)."""
    even = parities[1]
    ratios = []
    for model, ev in zip((released_model.model_indt, released_model.model_outdt), split_by_drift(even, SPLIT)):
        with torch.no_grad():
            predicted = model.rate(torch.as_tensor(np.stack([e["c"] for e in ev]))).sum().item()
        ratios.append(predicted / sum(e["n"] for e in ev))
    assert ratios[0] == pytest.approx(1.0, abs=0.05)
    assert 0.5 < ratios[1] < 0.9


def test_combined_evaluate_routes_by_delay(released_model, events):
    e = next(e for e in events if (e["x"][:, 0] <= SPLIT).any() and (e["x"][:, 0] > SPLIT).any())
    x = torch.as_tensor(e["x"])
    c = torch.as_tensor(np.repeat(e["c"][None], len(x), axis=0))
    late = x[:, 0] > SPLIT
    out = released_model.evaluate(c, x)
    torch.testing.assert_close(out[~late], released_model.model_indt.evaluate(c[~late], x[~late]))
    torch.testing.assert_close(out[late], released_model.model_outdt.evaluate(c[late], x[late]))


def test_save_load_roundtrip(released_model, events, tmp_path):
    save_model(released_model, tmp_path / "combined.pt", metadata={"sr": SR})
    loaded = load_model(tmp_path / "combined.pt")
    assert isinstance(loaded, CombinedDEModel)
    assert model_config(loaded.model_outdt) == model_config(released_model.model_outdt)
    for e in events[:20]:
        if e["n"]:
            x = torch.as_tensor(e["x"])
            c = torch.as_tensor(np.repeat(e["c"][None], len(x), axis=0))
            torch.testing.assert_close(loaded.evaluate(c, x), released_model.evaluate(c, x))


def test_legacy_loader(released_model, events, tmp_path):
    model = released_model.model_outdt
    # Pickle the model as if it were the original analysis class.
    legacy_cls = type("CNFWithRate", (ConditionalFlowWithRate,), {})
    legacy_cls.__module__ = "legacy_analysis.cnf.cnf_model"
    names = ["legacy_analysis", "legacy_analysis.cnf", "legacy_analysis.cnf.cnf_model"]
    for name in names:
        sys.modules[name] = types.ModuleType(name)
    sys.modules[names[-1]].CNFWithRate = legacy_cls
    try:
        model.__class__ = legacy_cls
        torch.save(model, tmp_path / "legacy.pt")
    finally:
        model.__class__ = ConditionalFlowWithRate
        for name in names:
            del sys.modules[name]
    loaded = load_legacy_model(tmp_path / "legacy.pt")
    assert type(loaded) is ConditionalFlowWithRate
    e = next(e for e in events if (e["x"][:, 0] > SPLIT).any())
    x = torch.as_tensor(e["x"][e["x"][:, 0] > SPLIT])
    c = torch.as_tensor(np.repeat(e["c"][None], len(x), axis=0))
    torch.testing.assert_close(loaded.evaluate(c, x), model.evaluate(c, x))


def test_cnf_scores_match_brute_force(released_model, events):
    ev = [e for e in events[:200] if e["c"][3] == events[0]["c"][3]]  # one photoionization level
    pi_rate = float(ev[0]["c"][3])
    large, cand, owner = placed(ev)
    res = cnf_scores(released_model, cand, large, pi_rate=pi_rate, batch_size=7)
    x = np.stack([cand["time"] - large["time"][owner]] + [cand[k] for k in list(cand)[1:]], axis=1)
    c = np.stack([large["area"][owner], large["x"][owner], large["y"][owner], np.full(len(x), pi_rate)], axis=1)
    s = np.exp(released_model.evaluate(torch.tensor(c, dtype=torch.float32),
                                       torch.tensor(x, dtype=torch.float32)).numpy().astype(float))
    np.testing.assert_allclose(res["s2_cnf_score"], s, rtol=1e-4)  # one large S2 per 1 s window; float32 batches
    np.testing.assert_array_equal(res["s2_cnf_nearest_dt"], x[:, 0])
    # A candidate of 1000 PE or more is not scored.
    big_cand = {k: v[:1].copy() for k, v in cand.items()}
    big_cand["area"][:] = 1e3
    assert cnf_scores(released_model, big_cand, large, pi_rate=pi_rate)["s2_cnf_score"][0] == 0


def test_cnf_scores_window_and_int64_times(released_model, events):
    e = next(e for e in events if e["n"])
    large, cand, _ = placed([e])
    t0 = 1_700_000_000_123_456_789  # ns since the epoch: not exact in float64
    one = {k: v[:1] for k, v in cand.items()}
    one["time"] = np.array([t0], dtype=np.int64)
    # Starts more than 1 s before the candidate but ends inside the window.
    big = dict(large, time=np.array([t0 - 1_000_000_100], dtype=np.int64),
               endtime=np.array([t0 - 999_999_950], dtype=np.int64))
    with_end = cnf_scores(released_model, one, big, pi_rate=float(e["c"][3]))
    assert with_end["s2_cnf_score"][0] > 0
    assert with_end["s2_cnf_nearest_dt"][0] == 1_000_000_100.0
    no_end = cnf_scores(released_model, one, {k: v for k, v in big.items() if k != "endtime"},
                        pi_rate=float(e["c"][3]))
    assert no_end["s2_cnf_score"][0] == 0


def test_simulation(released_model, events):
    torch.manual_seed(0)
    large, _, _ = placed(events[:200])
    pi_rate = float(events[0]["c"][3])
    sim = simulate_delayed_electrons(released_model, large, pi_rate=pi_rate, area_range=(0, np.inf),
                                     only_after_drift_threshold=False)
    assert len(sim) > 0
    assert np.all(np.diff(sim["time"]) >= 0)
    np.testing.assert_allclose(sim["time"] - sim["delta_t"],
                               np.round((sim["time"] - sim["delta_t"]) / 2e9) * 2e9, atol=1.0)
    late = simulate_delayed_electrons(released_model, large, pi_rate, area_range=(0, np.inf))
    assert np.all(late["delta_t"] > SPLIT)


def test_training_events_file_roundtrip(raw, tmp_path):
    save_training_events(tmp_path / "ev", raw[:50])  # ".npz" is added for saving and loading
    back = load_training_events(tmp_path / "ev")
    assert len(back) == 50
    for a, b in zip(raw[:50], back):
        np.testing.assert_array_equal(a["x"], b["x"])
        np.testing.assert_array_equal(a["c"], b["c"])
        assert a["n"] == b["n"] and a["run_id"] == b["run_id"]
    save_training_events(tmp_path / "empty.npz", [])
    assert load_training_events(tmp_path / "empty.npz") == []
