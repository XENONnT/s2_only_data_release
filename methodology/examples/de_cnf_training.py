"""Delayed-electron flow on the released training events of one science run.

Selects the events as the analysis did, retrains briefly on odd runs, and
compares with the released model trained on odd runs, both on the even runs.
The analysis trained with DEFAULT_STAGES (30 + 150 epochs); this short schedule
only shows the steps, and its model is not the released one.

    python examples/de_cnf_training.py [sr0|sr1|sr2]
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from s2only_ml.constants import CNF_DRIFT_SPLIT_NS  # noqa: E402
from s2only_ml.de_cnf import (  # noqa: E402
    DEEventDataset,
    Stage,
    batch_loss,
    build_model,
    clean_events,
    collate_events,
    load_model,
    load_training_events,
    reject_rate_outliers,
    split_by_drift,
    split_by_run_parity,
    train,
)

sr = sys.argv[1] if len(sys.argv) > 1 else "sr0"
split = CNF_DRIFT_SPLIT_NS[sr]
QUICK = (Stage("poisson", 1e-2, 5, 10.0), Stage("full", 5e-3, 5, 3.0))

raw = load_training_events(ROOT / f"data/de_cnf/training_events_{sr}.npz")
odd, even = split_by_run_parity(raw)
print(f"{sr}: {len(raw)} large S2s with {sum(e['n'] for e in raw)} S2s after them, "
      f"{len(odd)} in odd and {len(even)} in even runs")
odd, even = (clean_events(reject_rate_outliers(e, sr)) for e in (odd, even))
print(f"after the outlier rejection and cleaning: {len(odd)} and {len(even)} large S2s")


def test_loss(model, events):
    """Loss (Eq. 5) of all ``events`` as one batch. A few S2s outside the range of the
    training sample have extreme log-densities; the trimmed means drop them here,
    unlike in batches of 512 large S2s, which hold about 100 S2s out of drift."""
    data = DEEventDataset(events)
    with torch.no_grad():
        return batch_loss(*collate_events([data[i] for i in range(len(data))]), model).item()


torch.manual_seed(0)
released = load_model(ROOT / f"models/de_cnf/de_cnf_{sr}_odd.pt")
for pick, (region, x0, released_part) in enumerate(
    (("in drift", 0.0, released.model_indt), ("out of drift", split, released.model_outdt))
):
    train_ev, test_ev = split_by_drift(odd, split)[pick], split_by_drift(even, split)[pick]
    model = build_model(train_ev, x0_cut_off=x0, sr=sr)
    train(model, train_ev, test_ev, stages=QUICK, seed=0, verbose=False)
    with torch.no_grad():
        predicted = released_part.rate(torch.as_tensor(np.stack([e["c"] for e in test_ev]))).sum().item()
    print(f"{region}: test loss on even runs: short retraining {test_loss(model, test_ev):.3f}, "
          f"released model {test_loss(released_part, test_ev):.3f}; S2s after the large S2s of even runs: "
          f"{sum(e['n'] for e in test_ev)} observed, {predicted:.0f} predicted by the released model")
