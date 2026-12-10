r"""Convert the trained models of the analysis into the released file formats.

Run this once where the original model files are available. It needs
torch + nflows (DE CNF), dill + scikit-learn (BDTs), lightgbm (depth
regression) and tensorflow (S2 pattern check), but not the original
analysis code.

Examples::

    # DE CNF: pickled CombinedCNFWithRate -> portable state_dict file
    python tools/convert_legacy_models.py cnf model_combined_sr1_odd.pt models/de_cnf/de_cnf_sr1_odd.pt \
        --meta sr=sr1 parity=odd

    # DE or cathode BDT: dill-pickled HistGradientBoostingClassifier -> trees in .npz.
    # Run it with the scikit-learn version that wrote the pickle (1.2.2 for SR0/SR1,
    # 1.6.1 for SR2), e.g. in the analysis container of that time.
    python tools/convert_legacy_models.py bdt de_bdt_machine_sr1_odd_0526.dill models/de_bdt/de_bdt_sr1_odd.npz \
        --kind de --meta sr=sr1 parity=odd

    # Depth regression: dill-pickled LightGBM booster -> LightGBM text model
    python tools/convert_legacy_models.py zreg z_model.dill models/z_regression/z_regression.txt

    # S2 pattern: processing resource folder (constants.npz, registration.py, *.keras)
    # -> model file + shared optical map (created, or extended with new PMTs)
    python tools/convert_legacy_models.py pattern XENONnT_s2_optical_map_data_driven_ML_v0_2021_11_25 \
        models/s2_pattern/s2_pattern_sr0.npz --optical-map models/s2_pattern/optical_map.npz \
        --pe-floor 1e-3 --meta sr=sr0

Every conversion reloads the written file and checks it against the original
model (the S2 pattern model on the released Kr sample in data/s2_pattern).
Only convert files you trust: loading pickles or the processing layer code
executes code.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from s2only_ml import constants  # noqa: E402


def _meta(pairs):
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        out[key] = value
    return out


def convert_cnf(src, dst, meta):
    import torch

    from s2only_ml.de_cnf import CombinedDEModel, load_legacy_model, load_model, model_config, save_model

    model = load_legacy_model(src)
    if not isinstance(model, CombinedDEModel):
        raise TypeError(f"{src} holds a {type(model).__name__}, expected the combined model")
    save_model(model, dst, metadata=meta)
    reloaded = load_model(dst)
    c, x = _random_cnf_rows(model)
    if not torch.allclose(model.evaluate(c, x), reloaded.evaluate(c, x), rtol=0, atol=0, equal_nan=True):
        raise RuntimeError(f"{dst} does not reproduce the scores of {src}")
    print(f"wrote {dst}: drift split {reloaded.drift_threshold:.3g} ns, scores identical")
    print("  in drift :", model_config(reloaded.model_indt))
    print("  out drift:", model_config(reloaded.model_outdt))


def _random_cnf_rows(model, n=1000):
    """Conditions and isolated-S2 features over the typical ranges, delays on both sides of the split."""
    import torch

    g = torch.Generator().manual_seed(0)

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=g)

    pi_rate = float(model.model_indt.mean_c.flatten()[3])
    c = torch.stack([10 ** u(4, 6), u(-50, 50), u(-50, 50), torch.full((n,), pi_rate)], 1)
    dt = 10 ** u(4, 9)
    x = torch.stack([dt, u(100, 1000), u(-50, 50), u(-50, 50), u(5e3, 2e4), u(1e4, 4e4),
                     u(3e3, 1e4), u(0.6, 0.8), u(0.2, 1.0)], 1)
    return c, x


def convert_bdt(src, dst, kind, meta):
    import dill

    from s2only_ml.bdt.io import load_classifier, save_classifier

    with open(src, "rb") as f:
        clf = dill.load(f)
    clf = getattr(clf, "gbdt", clf)  # a training object holding the classifier
    features = constants.DE_BDT_FEATURES if kind == "de" else constants.CATHODE_BDT_FEATURES
    if clf.n_features_in_ != len(features):
        raise ValueError(f"{src} expects {clf.n_features_in_} features, not {len(features)}")
    sr = meta.get("sr")
    if kind == "de":
        threshold = constants.DE_BDT_THRESHOLD[sr][meta["parity"]]
        meta.setdefault("applies_to", f"runs with {meta['parity']} run_id")
    else:
        threshold = constants.CATHODE_BDT_THRESHOLD[sr]
        meta.setdefault("sideband_threshold", constants.CATHODE_BDT_THRESHOLD_80PCT[sr])
    save_classifier(dst, clf, features, threshold, source=Path(src).name, kind=f"{kind}_bdt", **meta)

    model, _ = load_classifier(dst)
    x = _bdt_check_rows(model)
    expected, got = clf.predict_proba(x)[:, 1], model.predict_proba(x)[:, 1]
    if not np.allclose(expected, got, rtol=0, atol=1e-12):
        raise RuntimeError(f"{dst} does not reproduce the scores of {src}")
    print(f"wrote {dst}: {model.n_trees} trees, threshold {threshold}, "
          f"max score difference {np.abs(expected - got).max():.1e} on {len(x)} rows")


def _bdt_check_rows(model, n=20000):
    """Rows spanning each feature's split thresholds, 30% exactly on one, 1% missing values."""
    rng = np.random.default_rng(0)
    x = np.empty((n, model.n_features))
    for j in range(model.n_features):
        thr = model.threshold[~model.is_leaf & (model.feature == j)]
        lo, hi = (thr.min(), thr.max()) if len(thr) else (0.0, 1.0)
        span = (hi - lo) or 1.0
        x[:, j] = rng.uniform(lo - 0.2 * span, hi + 0.2 * span, n)
        on = rng.random(n) < 0.3
        if len(thr):
            x[on, j] = rng.choice(thr, on.sum())
    x[rng.random(x.shape) < 0.01] = np.nan
    return x


def convert_zreg(src, dst):
    import dill

    with open(src, "rb") as f:
        booster = dill.load(f)
    booster.save_model(str(dst))
    import lightgbm as lgb

    x = np.random.default_rng(0).uniform([100, 0.5, 1, 0.2], [1000, 20, 40, 10], size=(10000, 4))
    if not np.array_equal(booster.predict(x), lgb.Booster(model_file=str(dst)).predict(x)):
        raise RuntimeError(f"{dst} does not reproduce the predictions of {src}")
    leaves = max(t["num_leaves"] for t in booster.dump_model()["tree_info"])
    print(f"wrote {dst}: {booster.num_trees()} trees, up to {leaves} leaves, "
          f"features {booster.feature_name()}, params {getattr(booster, 'params', {})}")


def convert_pattern(src_dir, dst, optical_map, pe_floor, meta):
    import importlib.util

    import keras

    from s2only_ml.s2_pattern import io, likelihood_model
    from s2only_ml.s2_pattern.model import build_model

    src_dir = Path(src_dir)
    # The processing layer code registers its Keras layers and reads constants.npz next to it.
    spec = importlib.util.spec_from_file_location("registration", src_dir / "registration.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    (keras_file,) = src_dir.glob("*.keras")
    original = keras.saving.load_model(keras_file, compile=False)
    with np.load(src_dir / "constants.npz") as c:
        const = {k: c[k] for k in ("alive_pmt_mask", "pmt_positions", "csys", "vmap")}

    model = build_model(const["pmt_positions"], const["alive_pmt_mask"], const["csys"], const["vmap"],
                        pe_floor=pe_floor)
    for layer in model.layers:
        if layer.weights:
            layer.set_weights(original.get_layer(layer.name).get_weights())
    io.save_model(dst, model, source=keras_file.stem, **meta)
    _merge_optical_map(optical_map, const["csys"], const["vmap"], const["alive_pmt_mask"])

    reloaded, _ = io.load_model(dst, optical_map)
    # Compare on the released Kr calibration events.
    with np.load(Path(__file__).resolve().parents[1] / "data/s2_pattern/kr83m_sr0.npz") as sample:
        inputs = {"xx": np.stack([sample["s2_x"], sample["s2_y"]], axis=1), "yy": sample["top_pattern"]}
    expected = keras.Model(original.input, original.get_layer("Likelihood").output).predict(inputs, verbose=0)
    got = likelihood_model(reloaded).predict(inputs, verbose=0)
    for name, e, g in zip(("loss term", "chi2/N_top"), expected, got):
        np.testing.assert_allclose(g, e, rtol=1e-5, err_msg=f"{dst}: {name} differs from {keras_file.name}")
    diff = max(float(np.max(np.abs(g - e) / np.abs(e))) for e, g in zip(expected, got))
    print(f"wrote {dst}: {int(const['alive_pmt_mask'].sum())} active PMTs, pe_floor {pe_floor}, "
          f"max relative difference to the processing model {diff:.1e}")


def _merge_optical_map(path, csys, vmap, alive):
    """Write the optical map, or add the columns of new PMTs to an existing one (checking the others)."""
    from s2only_ml.npz import npz_path
    from s2only_ml.s2_pattern import io

    path = npz_path(path)

    if not Path(path).exists():
        io.save_optical_map(path, csys, vmap, alive)
        return
    old = io.load_optical_map(path)
    if not np.array_equal(old["csys"], np.asarray(csys, dtype=np.float32)):
        raise ValueError(f"{path} has a different map grid")
    full, cols = old["vmap"].copy(), np.flatnonzero(alive)
    vmap = np.asarray(vmap, dtype=np.float32)
    known = ~np.isnan(full[:, cols]).all(axis=0)
    if not np.array_equal(full[:, cols[known]], vmap[:, known]):
        raise ValueError(f"{path} has a different map for PMTs already in it")
    full[:, cols] = vmap
    io.save_optical_map(path, csys, full)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["cnf", "bdt", "zreg", "pattern"])
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--kind", choices=["de", "cathode"], help="BDT type (for 'bdt')")
    parser.add_argument("--optical-map", help="shared optical map file (for 'pattern')")
    parser.add_argument("--pe-floor", type=float, help="clip lambda and k at this value (for 'pattern'; SR0: 1e-3)")
    parser.add_argument("--meta", nargs="*", help="key=value metadata stored with the model")
    args = parser.parse_args()
    meta = _meta(args.meta)
    if args.what == "cnf":
        convert_cnf(args.src, args.dst, meta)
    elif args.what == "bdt":
        if not args.kind:
            parser.error("--kind is required for bdt")
        convert_bdt(args.src, args.dst, args.kind, meta)
    elif args.what == "zreg":
        convert_zreg(args.src, args.dst)
    else:
        if not args.optical_map:
            parser.error("--optical-map is required for pattern")
        convert_pattern(args.src, args.dst, args.optical_map, args.pe_floor, meta)


if __name__ == "__main__":
    main()
