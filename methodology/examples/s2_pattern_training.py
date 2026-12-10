"""S2 pattern model on a released calibration sample (Kr-83m or radon).

Trains a new network with the PMT layout of SR0 and the schedule of the Kr
training notebook (c_dpe = 1.44 in the loss, as there) on the first 2/3 of
the sample, and compares chi2_pat / N_top of the last 1/3 with the released
SR0 model. From the radon sample it takes the S2s of 100 PE to 10^6 PE, the
range of the SR0 training; from both, the S2s reconstructed inside the
TPC radius. The analysis trained on other, larger samples
(the Kr notebook on 10^6 Kr S2s; the SR0 model on selected radon S2s, with
its own schedule), so the new network is not the released one.

    python examples/s2_pattern_training.py          # Kr-83m, about 1 minute
    python examples/s2_pattern_training.py radon    # radon, about 5 minutes
"""

import sys
import tempfile
from pathlib import Path

import keras
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s2only_ml.constants import TPC_RADIUS_CM  # noqa: E402
from s2only_ml.s2_pattern import (  # noqa: E402
    build_model,
    likelihood_model,
    load_model,
    save_model,
    train,
    train_test_split_ordered,
)
from s2only_ml.s2_pattern.io import load_optical_map  # noqa: E402

OPTICAL_MAP = ROOT / "models/s2_pattern/optical_map.npz"
RELEASED = ROOT / "models/s2_pattern/s2_pattern_sr0.npz"

keras.utils.set_random_seed(0)  # weight initialisation and batch order
SAMPLES = {"kr": "kr83m_sr0.npz", "radon": "radon_calibration.npz"}
name = sys.argv[1] if len(sys.argv) > 1 else "kr"
with np.load(ROOT / "data/s2_pattern" / SAMPLES[name]) as sample:
    positions = np.stack([sample["s2_x"], sample["s2_y"]], axis=1)
    keep = (sample["s2_area"] > 100) & (sample["s2_area"] < 1e6) & (np.hypot(*positions.T) < TPC_RADIUS_CM)
    positions, patterns = positions[keep], sample["top_pattern"][keep]
(train_pos, train_pat), (test_pos, test_pat) = train_test_split_ordered(positions, patterns)
print(f"{len(positions)} {name} S2s: {len(train_pos)} for training, {len(test_pos)} for testing")


def median_chi2(model):
    chi2 = likelihood_model(model).predict({"xx": test_pos, "yy": test_pat}, verbose=0)[1]
    return np.median(chi2)


released, _ = load_model(RELEASED, OPTICAL_MAP)
with np.load(RELEASED) as layout:
    alive, pmt_positions = layout["alive_pmt_mask"], layout["pmt_positions"]
optical_map = load_optical_map(OPTICAL_MAP)
model = build_model(pmt_positions, alive, optical_map["csys"], optical_map["vmap"][:, alive],
                    dpe_variance=1.44, pe_floor=1e-3)
history = train(model, train_pos, train_pat, validation=(test_pos, test_pat), verbose=0)
print(f"test loss over the {len(history)} stages: {history[0]['val_loss'][0]:.3f} -> {history[-1]['val_loss'][-1]:.3f}")

# Evaluate with the settings of the SR0 processing (c_dpe = 1.2, PE floor 1e-3).
with tempfile.TemporaryDirectory() as tmp:
    save_model(Path(tmp) / "trained", model)
    retrained, _ = load_model(Path(tmp) / "trained", OPTICAL_MAP, dpe_variance=1.2)
print(f"median chi2_pat / N_top of the test events: released SR0 model {median_chi2(released):.3f}, "
      f"network trained here {median_chi2(retrained):.3f}")
