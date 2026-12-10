"""Training loss of the delayed-electron model (Eq. 5).

For a batch of large S2s the loss is the sum of two trimmed means:

* the Poisson term ``-(n log mu - mu)``, averaged over large S2s, and
* the flow term ``-log p(u | c)``, averaged over all isolated S2s in the batch.

Each average drops about the fraction ``trim_ratio`` of the lowest and of
the highest values (:func:`trimmed_mean`), which limits the influence of
mis-reconstructed and piled-up entries (Sec. II).
"""

import torch

from ..constants import CNF_TRIM_RATIO

MODES = ("poisson", "flow", "full")


def trimmed_mean(values, trim_ratio=0.0):
    """Mean of the sorted values ``[int(n * r) : int(n * (1 - r))]``, ``r = trim_ratio``.

    As in the analysis, a single value gives an empty slice and NaN.
    """
    sorted_values, _ = torch.sort(values)
    n = len(sorted_values)
    start = int(n * trim_ratio)
    end = int(n * (1 - trim_ratio))
    return sorted_values[start:end].mean()


def batch_loss(c, x_list, n, model, mode="full", trim_ratio=CNF_TRIM_RATIO, eps=1e-9):
    """Loss for one batch from :func:`~s2only_ml.de_cnf.data.collate_events`.

    :param c: [B, c_dim] conditions.
    :param x_list: list of B tensors [n_i, x_dim] with the isolated-S2 features.
    :param n: [B] number of isolated S2s per large S2.
    :param model: a :class:`~s2only_ml.de_cnf.model.ConditionalFlowWithRate`.
    :param mode: ``"poisson"`` (rate term only), ``"flow"`` (flow term only)
        or ``"full"`` (both).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    poisson_term = torch.zeros(())
    flow_term = torch.zeros(())

    if mode != "flow":
        rate = model.rate_predictor(model.scale_c_func(c)).squeeze(-1)
        log_poisson = n.float() * torch.log(rate + eps) - rate
        poisson_term = -trimmed_mean(log_poisson, trim_ratio)

    if mode != "poisson":
        nonzero = torch.nonzero(n > 0, as_tuple=False).flatten()
        if len(nonzero) > 0:
            x_all = torch.cat([x_list[i] for i in nonzero], dim=0)
            c_all = torch.repeat_interleave(c[nonzero], n[nonzero].long(), dim=0)
            log_p, _ = model(x_all, c_all)
            flow_term = -trimmed_mean(log_p, trim_ratio)

    return poisson_term + flow_term
