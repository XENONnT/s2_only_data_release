import numpy as np
import pytest

pytest.importorskip("sklearn")

from conftest import released, released_sample  # noqa: E402

from s2only_ml.bdt import (  # noqa: E402
    apply_radial_correction,
    asimov_threshold,
    flat_weights_1d,
    flat_weights_2d,
    in_fiducial_volume,
    passes_cathode_bdt,
    passes_de_bdt,
    threshold_for_acceptance,
    load_classifier,
    time_parity_mask,
    train_cathode_bdt,
    train_de_bdt,
)


def subset(sample, mask):
    return {k: v[mask] for k, v in sample.items()}


@pytest.fixture(scope="module")
def de_trial():
    return released_sample("data/de_bdt/de_bdt_trial_sr1.npz")


@pytest.fixture(scope="module")
def cathode_trial():
    return released_sample("data/cathode_bdt/cathode_bdt_trial_sr1.npz")


def test_flat_weights_flatten_spectrum(cathode_trial):
    sel = (cathode_trial["s2_area"] > 100) & (cathode_trial["s2_area"] < 1000)
    sel &= (cathode_trial["z_naive"] > -150) & (cathode_trial["z_naive"] < 0)
    x, y = cathode_trial["s2_area"][sel], cathode_trial["z_naive"][sel]
    w = flat_weights_1d(x, 20, (100, 1000))
    hist, _ = np.histogram(x, bins=20, range=(100, 1000), weights=w)
    assert np.std(hist) / np.mean(hist) < 1e-6
    assert w.mean() == pytest.approx(1.0)
    w2 = flat_weights_2d(x, y, (5, 5))
    h2, _, _ = np.histogram2d(x, y, bins=[np.linspace(100, 1000, 6), np.linspace(-150, 0, 6)],
                              weights=w2)
    assert np.std(h2) / np.mean(h2) < 1e-6


def test_threshold_for_acceptance(de_trial):
    model, meta = load_classifier(released("models/de_bdt/de_bdt_sr1_odd.npz"))
    from s2only_ml.bdt import bdt_score

    s = bdt_score(model, subset(de_trial, de_trial["label"] == 1), meta["features"])[0]
    t = threshold_for_acceptance(s, 0.9)
    assert (s > t).mean() == pytest.approx(0.9, abs=1e-4)


def test_time_parity():
    t = np.array([0, 10, 25, 39])
    np.testing.assert_array_equal(time_parity_mask(t, "odd"), [False, True, False, True])
    np.testing.assert_array_equal(time_parity_mask(t, "even"), [True, False, True, False])


def test_asimov_threshold_prefers_separation(cathode_trial):
    from s2only_ml.bdt import bdt_score

    model, meta = load_classifier(released("models/cathode_bdt/cathode_bdt_sr1.npz"))
    scores = bdt_score(model, cathode_trial, meta["features"])[0]
    t, acc, surv = asimov_threshold(cathode_trial["label"], scores)
    assert 0 < t < 1 and acc > surv


def test_de_bdt_on_trial_sample(de_trial):
    odd = de_trial["run_id"] % 2 == 1
    sig, bkg = subset(de_trial, odd & (de_trial["label"] == 1)), subset(de_trial, odd & (de_trial["label"] == 0))
    res = train_de_bdt(sig, bkg)
    assert res.test_auc > 0.95
    assert res.test_signal_acceptance == pytest.approx(0.9, abs=0.02)
    # an event with a missing feature passes even a threshold no score reaches
    ev = {k: v[:2].copy() for k, v in bkg.items()}
    ev["s2_cnf_score"][0] = np.nan
    np.testing.assert_array_equal(passes_de_bdt(res.classifier, ev, 1.1), [True, False])


def test_cathode_bdt_on_trial_sample(cathode_trial):
    signal = cathode_trial["label"] == 1
    sig, bkg = subset(cathode_trial, signal), subset(cathode_trial, ~signal)
    res = train_cathode_bdt(sig, bkg, sr="sr1", target_acceptance=0.8)
    assert res.test_auc > 0.8
    assert res.test_signal_acceptance == pytest.approx(0.8, abs=0.03)
    assert 0 < res.threshold < 1 and res.test_signal_acceptance > res.test_background_survival
    assert passes_cathode_bdt(res.classifier, sig, res.threshold).mean() > \
        passes_cathode_bdt(res.classifier, bkg, res.threshold).mean()


def test_depth_calibration_and_regression():
    from s2only_ml.bdt import calibrate_true_depth, predict_z, regression_target

    sim = released_sample("data/z_regression/z_trial.npz")
    z, keep, coef = calibrate_true_depth(sim["z_truth"], sim["z"])
    assert np.all((z[keep] <= 0) & (z[keep] > -250))
    drift = (sim["z"] > -140) & (sim["z"] < -10)
    assert np.median(np.abs(z - sim["z"])[drift]) < 2  # the calibrated true depth follows z
    with pytest.raises(ValueError):
        regression_target([-1.0, 0.5])

    lgb = pytest.importorskip("lightgbm")
    from s2only_ml.bdt import train_z_regressor

    booster, (x_valid, z_valid) = train_z_regressor(subset(sim, keep), z[keep], num_boost_round=100)
    z_pred = predict_z(booster, inputs=x_valid)
    assert np.all((z_pred <= 0) & (z_pred >= -148.6515))
    released_model = lgb.Booster(model_file=str(released("models/z_regression/z_regression.txt")))
    for model in (booster, released_model):
        assert np.median(np.abs(predict_z(model, inputs=x_valid) - z_valid)[z_valid > -148]) < 15


def test_radial_correction_and_fv():
    x, y, r = apply_radial_correction([30.0, 0.0, 6.0], [40.0, 0.0, 8.0], [5.0, 1.0, -12.0])
    np.testing.assert_allclose(r, [55.0, 0.0, 2.0])  # r = 0 stays at the origin
    np.testing.assert_allclose([x[0], y[0]], [33.0, 44.0])
    np.testing.assert_array_equal(in_fiducial_volume([59.0, 60.0, 60.2], "sr0"), [True, True, False])
    np.testing.assert_array_equal(in_fiducial_volume([59.0, 59.6, 59.7], "sr1"), [True, False, False])


def test_classifier_io(tmp_path):
    from s2only_ml.bdt import TreeEnsemble, bdt_score, load_classifier, save_classifier

    trial = released_sample("data/de_bdt/de_bdt_trial_sr1.npz")
    sig = subset(trial, trial["label"] == 1)
    bkg = subset(trial, trial["label"] == 0)
    res = train_de_bdt(subset(sig, np.arange(len(sig["label"])) < 3000), subset(bkg, np.arange(len(bkg["label"])) < 3000))
    save_classifier(tmp_path / "de.npz", res.classifier, res.features, res.threshold, sr="test")
    clf, meta = load_classifier(tmp_path / "de.npz")
    assert isinstance(clf, TreeEnsemble) and clf.n_trees == res.classifier.n_iter_
    assert meta["threshold"] == res.threshold and meta["sr"] == "test"
    assert meta["features"] == list(res.features)

    # Same probabilities as scikit-learn, also for missing values and values on a split threshold.
    x = np.stack([np.asarray(sig[f], dtype=np.float64) for f in res.features], axis=1)
    x[::7, 2] = np.nan
    x[1::7, 0] = clf.threshold[~clf.is_leaf & (clf.feature == 0)][0]
    np.testing.assert_allclose(clf.predict_proba(x), res.classifier.predict_proba(x), rtol=0, atol=1e-15)
    np.testing.assert_allclose(bdt_score(clf, sig, res.features)[0],
                               bdt_score(res.classifier, sig, res.features)[0], rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        clf.predict_proba(x[:, :3])

    # A file name without ".npz" names the same file for saving and loading.
    save_classifier(tmp_path / "plain", clf, res.features)
    assert (tmp_path / "plain.npz").exists()
    np.testing.assert_array_equal(load_classifier(tmp_path / "plain")[0].decision_function(x),
                                  clf.decision_function(x))
