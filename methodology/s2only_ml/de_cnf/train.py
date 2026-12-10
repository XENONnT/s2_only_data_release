"""Training procedure of the delayed-electron model (Sec. II).

Per science run, four models are trained: {in drift, out of drift} x {odd,
even runs}. A model trained on odd runs is used to evaluate and simulate
even runs and vice versa. Training runs in stages:

1. ``poisson``: only the rate network, 30 epochs, learning rate 1e-2;
2. ``full``: rate network and flow together, 150 epochs, learning rate 2e-2.

Each stage uses AdamW, gradient-norm clipping, and halves the learning rate
when the test loss has not improved (by more than 1e-4 relative) for 9
epochs in a row (``ReduceLROnPlateau(factor=0.5, patience=8)``).
"""

import warnings
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from ..constants import CNF_RATE_HIDDEN_MIN, CNF_TRIM_RATIO
from .data import N_FEATURES, DEEventDataset, collate_events, standardization
from .loss import batch_loss
from .model import ConditionalFlowWithRate


@dataclass
class Stage:
    mode: str
    lr: float
    epochs: int
    max_grad_norm: float


DEFAULT_STAGES = (
    Stage("poisson", lr=1e-2, epochs=30, max_grad_norm=10.0),
    Stage("full", lr=2e-2, epochs=150, max_grad_norm=3.0),
)


def default_architecture(x_dim, c_dim, n_isolated, sr="sr2"):
    """Network size used in the analysis for ``n_isolated`` training S2s.

    Flow: hidden units H = max(8, int(1.5 x_dim)), or max(8, int(0.75 x_dim))
    if 2 (x_dim + c_dim) H > 0.1 n_isolated; 4 blocks below 20000 isolated
    S2s, else 5. Rate network: max(m, 2 c_dim) hidden units with m = 8 for
    SR0 and SR1 and 32 for SR2 (``CNF_RATE_HIDDEN_MIN``), as in the released
    models.
    """
    flow_hidden = max(8, int(1.5 * x_dim))
    if 2 * (x_dim + c_dim) * flow_hidden > 0.10 * n_isolated:
        flow_hidden = max(8, int(0.75 * x_dim))
    flow_layers = 4 if n_isolated < 20_000 else 5
    rate_hidden = max(CNF_RATE_HIDDEN_MIN[sr], 2 * c_dim)
    return dict(flow_hidden=flow_hidden, flow_layers=flow_layers, rate_hidden=rate_hidden)


def check_events(events):
    """Raise unless every event has the 9 features and no NaN (i.e. after :func:`clean_events`)."""
    for e in events:
        x = np.asarray(e["x"])
        if x.ndim != 2 or x.shape[1] != N_FEATURES or np.isnan(x).any() or len(x) != e["n"]:
            raise ValueError("events must be cleaned first: 9 feature columns, no NaN, n = len(x)")


def build_model(events_train, x0_cut_off, sr="sr2", **architecture):
    """Create an untrained model with standardisation fitted on ``events_train``.

    ``x0_cut_off`` is 0 for the in-drift model and the drift split for the
    out-of-drift model. Architecture keywords default to
    :func:`default_architecture` for science run ``sr``.
    """
    check_events(events_train)
    mean_x, scale_x, mean_c, scale_c = standardization(events_train)
    x_dim, c_dim = len(mean_x), len(mean_c)
    n_isolated = sum(int(e["n"]) for e in events_train)
    arch = default_architecture(x_dim, c_dim, n_isolated, sr)
    arch.update(architecture)
    return ConditionalFlowWithRate(
        x_dim, c_dim, mean_x, scale_x, mean_c, scale_c, x0_cut_off=x0_cut_off, **arch
    )


def _set_trainable(model, mode):
    for p in model.flow.parameters():
        p.requires_grad = mode in ("flow", "full")
    for p in model.rate_predictor.parameters():
        p.requires_grad = mode in ("poisson", "full")


def train(
    model,
    events_train,
    events_test,
    stages=DEFAULT_STAGES,
    batch_size=512,
    trim_ratio=CNF_TRIM_RATIO,
    seed=None,
    verbose=True,
):
    """Train ``model`` in place and return the loss history.

    :param events_train, events_test: cleaned events of one delay-time region,
        e.g. from :func:`~s2only_ml.de_cnf.data.split_by_drift`.
    :param seed: if given, seeds the global ``torch`` RNG, which shuffles the
        training batches each epoch, and the NumPy RNG that puts the test
        events in a random order once (as the analysis did; the test loss is
        a mean of per-batch trimmed means, so the order matters).
    :returns: dict of per-epoch ``train_loss``, ``test_loss`` and ``stage``
        arrays. Losses of the two stages are not comparable (the ``poisson``
        stage has no flow term).
    """
    check_events(events_train)
    check_events(events_test)
    if len(events_train) % batch_size == 1:
        warnings.warn("the last training batch holds one large S2, whose trimmed-mean loss is NaN; "
                      "choose another batch_size")
    if seed is not None:
        torch.manual_seed(seed)
    train_loader = DataLoader(
        DEEventDataset(events_train),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_events,
    )
    test_order = np.random.default_rng(seed).permutation(len(events_test))
    events_test = [events_test[i] for i in test_order]
    for start in range(0, len(events_test), batch_size):
        batch = events_test[start : start + batch_size]
        if len(batch) == 1 or sum(int(e["n"]) for e in batch) == 1:
            warnings.warn(f"test batch {start // batch_size} holds one large S2 or one isolated S2: its "
                          "trimmed-mean loss, and so the test loss that sets the learning rate, is NaN; "
                          "choose another batch_size")
            break
    test_loader = DataLoader(
        DEEventDataset(events_test),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_events,
    )

    history = {"train_loss": [], "test_loss": [], "stage": []}
    for stage in stages:
        _set_trainable(model, stage.mode)
        optimizer = torch.optim.AdamW(model.parameters(), lr=stage.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=8
        )
        for epoch in range(1, stage.epochs + 1):
            model.train()
            train_loss, steps = 0.0, 0
            for c, x, n in train_loader:
                if int(n.sum()) == 0:
                    continue
                loss = batch_loss(c, x, n, model, mode=stage.mode, trim_ratio=trim_ratio)
                optimizer.zero_grad()
                loss.backward()
                clip_grad_norm_(model.parameters(), stage.max_grad_norm)
                optimizer.step()
                train_loss += loss.item()
                steps += 1

            model.eval()
            test_loss, test_steps = 0.0, 0
            with torch.no_grad():
                for c, x, n in test_loader:
                    test_loss += batch_loss(
                        c, x, n, model, mode=stage.mode, trim_ratio=trim_ratio
                    ).item()
                    test_steps += 1
            train_loss /= max(steps, 1)
            test_loss /= max(test_steps, 1)
            scheduler.step(test_loss)
            history["train_loss"].append(train_loss)
            history["test_loss"].append(test_loss)
            history["stage"].append(stage.mode)
            if verbose:
                print(
                    f"[{stage.mode} {epoch}/{stage.epochs}] train {train_loss:.4f} "
                    f"test {test_loss:.4f} lr {optimizer.param_groups[0]['lr']:.2e}"
                )

    _set_trainable(model, "full")
    model.eval()
    return {k: np.asarray(v) for k, v in history.items()}
