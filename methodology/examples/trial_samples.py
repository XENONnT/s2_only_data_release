"""Released BDT and depth models on the trial samples, and retraining on them.

The trial samples in data/ are small subsets for trying the code, not the
training samples: the retrained models differ from the released ones.

    python examples/trial_samples.py [sr0|sr1|sr2]
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s2only_ml.bdt import (  # noqa: E402
    calibrate_true_depth,
    load_classifier,
    passes_de_bdt,
    predict_z,
    train_cathode_bdt,
    train_de_bdt,
    train_z_regressor,
)

sr = sys.argv[1] if len(sys.argv) > 1 else "sr1"


def split(sample, mask):
    return {k: v[mask] for k, v in sample.items()}


# DE BDT: the released model of each run parity reproduces the decisions of the processing.
de = dict(np.load(ROOT / f"data/de_bdt/de_bdt_trial_{sr}.npz"))
odd_run = de["run_id"] % 2 == 1
passed = np.empty(len(odd_run), dtype=bool)
for parity, runs in (("odd", odd_run), ("even", ~odd_run)):
    model, meta = load_classifier(ROOT / f"models/de_bdt/de_bdt_{sr}_{parity}.npz")
    passed[runs] = passes_de_bdt(model, split(de, runs), meta["threshold"])
signal = de["label"] == 1
print(f"released DE BDT: same decision as the processing for {np.mean(passed == de['cut_bdt_de']):.2%} "
      f"of the events; keeps {passed[signal].mean():.1%} of the signal, {passed[~signal].mean():.2%} of the DEs")

result = train_de_bdt(split(de, signal & odd_run), split(de, ~signal & odd_run))
print(f"retrained DE BDT (odd runs): AUC {result.test_auc:.3f}, threshold {result.threshold:.3f}, "
      f"DE survival {result.test_background_survival:.2%} at {result.test_signal_acceptance:.0%} signal acceptance")

# Cathode BDT
cathode = dict(np.load(ROOT / f"data/cathode_bdt/cathode_bdt_trial_{sr}.npz"))
signal = cathode["label"] == 1
# The Asimov-significance maximum needs the full simulation; on a trial sample
# compare the threshold at 80% signal acceptance instead.
result = train_cathode_bdt(split(cathode, signal), split(cathode, ~signal), sr, target_acceptance=0.8)
_, meta = load_classifier(ROOT / f"models/cathode_bdt/cathode_bdt_{sr}.npz")
print(f"retrained cathode BDT: AUC {result.test_auc:.3f}, threshold {result.threshold:.3f} at "
      f"{result.test_signal_acceptance:.0%} signal acceptance in the width band "
      f"(released model: {meta['sideband_threshold']}), cathode survival {result.test_background_survival:.1%}")

# Depth regression
z = dict(np.load(ROOT / "data/z_regression/z_trial.npz"))
z_target, keep, _ = calibrate_true_depth(z["z_truth"], z["z"])
try:
    import lightgbm as lgb
except ImportError:
    sys.exit("depth regression skipped: needs lightgbm")
released = lgb.Booster(model_file=str(ROOT / "models/z_regression/z_regression.txt"))
booster, (x_valid, z_valid) = train_z_regressor(split(z, keep), z_target[keep], num_boost_round=200)
drift = z_valid > -148
for name, model in (("released", released), ("retrained (200 rounds)", booster)):
    residual = predict_z(model, inputs=x_valid)[drift] - z_valid[drift]
    print(f"{name} depth regression: median |z_pred - z| = {np.median(np.abs(residual)):.1f} cm in the drift region")
