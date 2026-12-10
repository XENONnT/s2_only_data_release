"""S2 pattern model: the released SR0/SR1 networks and optical map, the likelihood
equations and the training, on the released Kr-83m and radon calibration samples."""

import numpy as np
import pytest
from scipy.special import gammaln

from conftest import released, released_sample

from s2only_ml.constants import PATTERN_DPE_VARIANCE, TPC_RADIUS_CM

tf = pytest.importorskip("tensorflow")

from s2only_ml.s2_pattern import io as pattern_io  # noqa: E402
from s2only_ml.s2_pattern import model as pattern_model  # noqa: E402
from s2only_ml.s2_pattern import Stage, initial_pmt_weights, train, train_test_split_ordered  # noqa: E402

MAP = "models/s2_pattern/optical_map.npz"
SAMPLE = "data/s2_pattern/kr83m_sr0.npz"
RADON = "data/s2_pattern/radon_calibration.npz"


@pytest.fixture(scope="module")
def released_model():
    return pattern_io.load_model(released("models/s2_pattern/s2_pattern_sr1.npz"), released(MAP))


@pytest.fixture(scope="module")
def kr():
    """Positions [n, 2] and top-array patterns [n, 253] of the released Kr-83m S2s."""
    sample = released_sample(SAMPLE)
    return np.stack([sample["s2_x"], sample["s2_y"]], axis=1), sample["top_pattern"]


@pytest.fixture(scope="module")
def radon():
    """The first 500 radon S2s of 100 PE to 10^6 PE inside the TPC: positions and top-array patterns."""
    sample = released_sample(RADON)
    pos = np.stack([sample["s2_x"], sample["s2_y"]], axis=1)
    keep = (sample["s2_area"] > 100) & (sample["s2_area"] < 1e6) & (np.hypot(*pos.T) < TPC_RADIUS_CM)
    return pos[keep][:500], sample["top_pattern"][keep][:500]


@pytest.fixture(scope="module")
def positions(kr):
    return kr[0][:500]


@pytest.fixture(scope="module")
def patterns(kr):
    return kr[1][:500]


def fractions(model, positions):
    """Light fractions of the active PMTs predicted by ``model``."""
    blank = np.zeros((len(positions), len(model.get_layer("Kill_dead_pmt").alive_mask)), dtype=np.float32)
    return pattern_model.fraction_model(model).predict({"xx": positions, "yy": blank}, verbose=0)


def reference_likelihood(k, frac, sigma, gamma, c_dpe, floor=0.1):
    """Eqs. (11) and (13) written out in NumPy."""
    lam = frac * k.sum(axis=1, keepdims=True)
    log_ratio = (k * np.log(lam) - gammaln(k + 1)) - (lam * np.log(lam) - gammaln(lam + 1))
    g = c_dpe * lam + (sigma * lam**gamma) ** 2 + floor
    neg2_log_l = -2 * (log_ratio * lam / g - 0.5 * np.log(2 * np.pi * g))
    chi2 = -2 * log_ratio * lam / g
    return neg2_log_l.mean(axis=1), chi2.mean(axis=1)


def test_released_sample(kr):
    sample = released_sample(SAMPLE)
    assert len(sample["time"]) == 5740 and len(np.unique(sample["run_id"])) == 10
    pos, pat = kr
    assert pat.shape == (5740, 253) and np.isfinite(pos).all() and np.isfinite(pat).all()
    assert np.all(np.hypot(*pos.T) < 60)
    assert np.all(pat.sum(axis=1) < sample["s2_area"])  # top array only
    rn = released_sample(RADON)
    assert rn["top_pattern"].shape == (41810, 253) and "run_id" not in rn
    assert np.isfinite(rn["top_pattern"]).all() and np.isfinite(rn["s2_x"]).all()


def test_feature_values_simple_case():
    layer = pattern_model.PMTGeometryFeatures(np.array([[10.0, 0.0]]), tpc_radius=50.0)
    f = layer(np.zeros((1, 1, 2), dtype=np.float32)).numpy()[0, 0]
    assert f[0] == pytest.approx(0.2)  # distance to the PMT / R
    assert f[6] == 0 and f[7] == 1  # r / R and distance to the wall
    assert (f[8], f[9]) == (10.0, 0.0)  # PMT position in cm
    assert f[10] == pytest.approx(26.30 / 2 / 50.0)


def test_knn_interpolation_numpy_vs_keras(released_model, positions):
    layer = released_model[0].get_layer("infermc")
    mc_tf = pattern_model.SimulatedPattern(layer.map_coordinates, layer.map_values)([positions, None]).numpy()
    mc_np = pattern_model.knn_interpolate(positions, layer.map_coordinates, layer.map_values)
    np.testing.assert_allclose(mc_tf, mc_np / mc_np.sum(axis=1, keepdims=True), rtol=1e-4, atol=1e-7)
    assert np.all(initial_pmt_weights(released_model[0], positions) > 0)


@pytest.mark.parametrize("c_dpe", [1.2, 1.44])
def test_likelihood_layer_matches_equations(released_model, positions, patterns, c_dpe):
    model, _ = released_model
    frac = fractions(model, positions[:64])
    k = np.maximum(patterns[:64, model.get_layer("Kill_dead_pmt").alive_mask], 0)
    n_pmts = frac.shape[1]
    sigma, power = (w.astype(np.float32) for w in model.get_layer("Likelihood").get_weights())
    layer = pattern_model.PatternLikelihood(n_pmts, dpe_variance=c_dpe)
    layer.build([(None, n_pmts), (None, n_pmts)])
    layer.set_weights([sigma, power])
    loss, chi2 = (t.numpy() for t in layer([frac, k]))
    ref_neg2, ref_chi2 = reference_likelihood(k.astype(float), frac.astype(float), 0.1 * sigma, power, c_dpe)
    np.testing.assert_allclose(chi2, ref_chi2, rtol=2e-3)
    np.testing.assert_allclose(loss, ref_neg2 / 2, rtol=2e-3, atol=1e-5)


def test_pe_floor_clips_after_area():
    frac = np.array([[0.5, 0.5, 0.0]], dtype=np.float32)
    k = np.array([[3.0, 2.0, 0.0]], dtype=np.float32)
    plain = pattern_model.PatternLikelihood(3)
    plain.build([(None, 3), (None, 3)])
    assert np.isnan(plain([frac, k])[1].numpy()[0])  # lam = 0 on the third PMT
    floored = pattern_model.PatternLikelihood(3, pe_floor=1e-3)
    floored.build([(None, 3), (None, 3)])
    lam = np.maximum(frac * 5.0, 1e-3)
    kk = np.maximum(k, 1e-3)
    log_ratio = (kk * np.log(lam) - gammaln(kk + 1)) - (lam * np.log(lam) - gammaln(lam + 1))
    g = PATTERN_DPE_VARIANCE * lam + (0.1 * lam) ** 2 + 0.1
    np.testing.assert_allclose(floored([frac, k])[1].numpy(), (-2 * log_ratio * lam / g).mean(), rtol=1e-4)


@pytest.mark.parametrize("sample", ["kr", "radon"])
def test_released_models(request, sample):
    """The released models describe the calibration S2s: chi2_pat / N_top near 1."""
    positions, patterns = request.getfixturevalue(sample)
    positions, patterns = positions[:500], patterns[:500]
    for sr, n_alive, pe_floor in (("sr0", 248, 1e-3), ("sr1", 246, None)):
        model, meta = pattern_io.load_model(released(f"models/s2_pattern/s2_pattern_{sr}.npz"), released(MAP))
        assert meta["dpe_variance"] == PATTERN_DPE_VARIANCE and meta["pe_floor"] == pe_floor
        frac = fractions(model, positions)
        assert frac.shape == (len(positions), n_alive)
        np.testing.assert_allclose(frac.sum(axis=1), 1.0, rtol=1e-5)
        loss, chi2 = pattern_model.likelihood_model(model).predict({"xx": positions, "yy": patterns}, verbose=0)
        assert loss.shape == chi2.shape == (len(positions),) and np.all(np.isfinite(chi2))
        assert 0.8 < np.median(chi2) < 2.0, (sr, np.median(chi2))


def test_save_load_roundtrip(released_model, positions, patterns, tmp_path):
    model, meta = released_model
    pattern_io.save_model(tmp_path / "model", model, sr="test")  # ".npz" is added for saving and loading
    loaded, meta2 = pattern_io.load_model(tmp_path / "model", released(MAP))
    assert meta2 == {**{k: meta[k] for k in ("dpe_variance", "pe_floor", "conv_channels", "tpc_radius",
                                             "n_neighbors")}, "sr": "test"}
    for a, b in zip(loaded.get_weights(), model.get_weights()):
        np.testing.assert_array_equal(a, b)
    inputs = {"xx": positions, "yy": patterns}

    def chi2(net):
        return pattern_model.likelihood_model(net).predict(inputs, verbose=0)[1]

    np.testing.assert_array_equal(chi2(loaded), chi2(model))
    larger_c, _ = pattern_io.load_model(tmp_path / "model", released(MAP), dpe_variance=1.44)
    assert np.median(chi2(larger_c)) < np.median(chi2(model))


def test_settings_stored_with_model(released_model, tmp_path):
    layer = released_model[0].get_layer("infermc")
    alive = released_model[0].get_layer("Kill_dead_pmt").alive_mask
    pmts = released_model[0].get_layer("adv_coord_transform").pmt_positions
    om = pattern_io.load_optical_map(released(MAP))
    model = pattern_model.build_model(pmts, alive, om["csys"], om["vmap"][:, alive], pe_floor=1e-3,
                                      conv_channels=(16, 8), n_neighbors=3)
    assert layer.k == 4
    pattern_io.save_model(tmp_path / "model.npz", model)
    loaded, meta = pattern_io.load_model(tmp_path / "model.npz", released(MAP))
    assert meta["pe_floor"] == 1e-3 and loaded.get_layer("Likelihood").pe_floor == 1e-3
    assert meta["conv_channels"] == [16, 8] and loaded.get_layer("infermc").k == 3
    for a, b in zip(loaded.get_weights(), model.get_weights()):
        np.testing.assert_array_equal(a, b)


def test_weight_shape_mismatch(released_model, tmp_path):
    pattern_io.save_model(tmp_path / "model.npz", released_model[0])
    with np.load(tmp_path / "model.npz") as data:
        arrays = dict(data)
    del arrays["weight_12"]
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError):
        pattern_io.load_model(tmp_path / "bad.npz", released(MAP))


def test_training_on_kr(kr):
    """Two short stages on the Kr S2s with the SR0 layout lower the test loss."""
    with np.load(released("models/s2_pattern/s2_pattern_sr0.npz")) as layout:
        alive, pmts = layout["alive_pmt_mask"], layout["pmt_positions"]
    om = pattern_io.load_optical_map(released(MAP))
    model = pattern_model.build_model(pmts, alive, om["csys"], om["vmap"][:, alive], dpe_variance=1.44,
                                      pe_floor=1e-3)
    (train_pos, train_pat), test = train_test_split_ordered(*kr)
    schedule = (Stage(1e-2, 3, False, False), Stage(1e-4, 1, True, True))
    sigma = model.get_layer("Likelihood").get_weights()
    history = train(model, train_pos, train_pat, validation=test, schedule=schedule, verbose=0)
    assert len(history) == 2 and len(history[0]["loss"]) == 3
    assert history[1]["val_loss"][-1] < history[0]["val_loss"][0]
    with pytest.raises(ValueError):  # outside the TPC radius
        train(model, np.array([[70.0, 0.0]]), train_pat[:1], schedule=schedule, verbose=0)
    assert np.all(np.isfinite(history[1]["val_loss"]))
    assert not all(np.array_equal(a, b) for a, b in zip(sigma, model.get_layer("Likelihood").get_weights()))


def test_train_test_split_ordered():
    pos, pat = np.arange(9).reshape(9, 1), np.arange(9) * 10
    (a, b), (c, d) = train_test_split_ordered(pos, pat)
    np.testing.assert_array_equal(a.ravel(), np.arange(6))
    np.testing.assert_array_equal(d, [60, 70, 80])
