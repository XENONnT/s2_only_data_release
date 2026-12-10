"""Delayed-electron model: a Poisson rate network plus a conditional normalizing flow.

For a large S2 with condition vector ``c`` (Eq. 1) the model predicts

* the expected number of following isolated S2s, ``mu(c)`` (Eq. 3), and
* the density of their features, ``p(u | c)`` (Eq. 4),

so that the per-event log-likelihood is Eq. (5)::

    log L = n log mu(c) - mu(c) + sum_j log p(u_j | c)

The flow is a stack of ``[ReversePermutation -> MaskedAffineAutoregressive]``
blocks from ``nflows``. The flow acts on transformed features: feature 0
(delay) and feature 4 (w50) become ``log10`` of their distance to a fixed
lower bound, the others and the condition are standardised. ``log p`` is the
flow density of the transformed features; the Jacobian of this fixed
transform is not included.

Attribute and buffer names match the models of the analysis, so their
``state_dict`` loads directly (see :mod:`s2only_ml.de_cnf.io`).
"""

import numpy as np
import torch
import torch.nn as nn
from nflows.distributions import StandardNormal
from nflows.flows import Flow
from nflows.transforms import (
    CompositeTransform,
    MaskedAffineAutoregressiveTransform,
    ReversePermutation,
)

from ..constants import CNF_W50_LOWER_BOUND_NS

_EPS = 1e-9


class ConditionalFlowWithRate(nn.Module):
    """Rate network and conditional flow for one delay-time region.

    :param x_dim: number of isolated-S2 features (9 in the analysis).
    :param c_dim: number of condition features (4 in the analysis).
    :param mean_x, scale_x: per-feature mean and standard deviation of the
        training features (e.g. from ``sklearn.preprocessing.StandardScaler``).
        Entries 0 and 4 are stored but not used, because those features are
        log-transformed instead.
    :param mean_c, scale_c: the same for the condition vector.
    :param flow_hidden: hidden units of each autoregressive network.
    :param flow_layers: number of permutation + autoregressive blocks.
    :param rate_hidden: hidden units of the rate network.
    :param x0_cut_off: lower bound of the delay time [ns]; 0 for the
        in-drift model and the drift split for the out-of-drift model.
    :param x4_cut_off: lower bound of the S2 width w50 [ns].
    """

    def __init__(
        self,
        x_dim,
        c_dim,
        mean_x,
        scale_x,
        mean_c,
        scale_c,
        flow_hidden=128,
        flow_layers=4,
        rate_hidden=64,
        x0_cut_off=0.0,
        x4_cut_off=CNF_W50_LOWER_BOUND_NS,
    ):
        super().__init__()
        if x_dim < 5:
            raise ValueError("x_dim must be at least 5 (features 0 and 4 are log-transformed)")
        self._x_dim = int(x_dim)
        self._c_dim = int(c_dim)
        self.x0_cut_off = float(x0_cut_off)
        self.x4_cut_off = float(x4_cut_off)

        def _buffer(values, dim):
            return torch.as_tensor(np.asarray(values), dtype=torch.float32).reshape(1, dim)

        self.register_buffer("mean_x", _buffer(mean_x, x_dim))
        self.register_buffer("scale_x", _buffer(scale_x, x_dim))
        self.register_buffer("mean_c", _buffer(mean_c, c_dim))
        self.register_buffer("scale_c", _buffer(scale_c, c_dim))

        transforms = []
        for _ in range(flow_layers):
            # A fixed (not random) permutation keeps results reproducible.
            transforms.append(ReversePermutation(features=x_dim))
            transforms.append(
                MaskedAffineAutoregressiveTransform(
                    features=x_dim,
                    hidden_features=flow_hidden,
                    context_features=c_dim,
                    num_blocks=2,
                    use_residual_blocks=True,
                )
            )
        self.flow = Flow(CompositeTransform(transforms), StandardNormal([x_dim]))

        self.rate_predictor = nn.Sequential(
            nn.Linear(c_dim, rate_hidden),
            nn.ReLU(),
            nn.Linear(rate_hidden, 1),
            nn.Softplus(),
        )

    # -- transforms ----------------------------------------------------------
    def scale_x_func(self, x):
        """Map raw features to the flow's space (log for 0 and 4, z-score for the rest)."""
        x0 = torch.log10(x[..., 0:1] - self.x0_cut_off + _EPS)
        x4 = torch.log10(x[..., 4:5] - self.x4_cut_off + _EPS)
        x1_3 = (x[..., 1:4] - self.mean_x[..., 1:4]) / (self.scale_x[..., 1:4] + _EPS)
        x5_end = (x[..., 5:] - self.mean_x[..., 5:]) / (self.scale_x[..., 5:] + _EPS)
        return torch.cat([x0, x1_3, x4, x5_end], dim=-1)

    def unscale_x_func(self, x_scaled):
        """Inverse of :meth:`scale_x_func`."""
        x0 = self.x0_cut_off + torch.pow(10.0, x_scaled[..., 0:1])
        x4 = self.x4_cut_off + torch.pow(10.0, x_scaled[..., 4:5])
        x1_3 = x_scaled[..., 1:4] * (self.scale_x[..., 1:4] + _EPS) + self.mean_x[..., 1:4]
        x5_end = x_scaled[..., 5:] * (self.scale_x[..., 5:] + _EPS) + self.mean_x[..., 5:]
        return torch.cat([x0, x1_3, x4, x5_end], dim=-1)

    def scale_c_func(self, c):
        return (c - self.mean_c) / (self.scale_c + _EPS)

    # -- likelihood ------------------------------------------------------------
    def forward(self, x, c):
        """``(log p(u|c), mu(c))`` for paired rows of ``x`` [B, x_dim] and ``c`` [B, c_dim]."""
        scaled_c = self.scale_c_func(c)
        log_prob = self.flow.log_prob(inputs=self.scale_x_func(x), context=scaled_c)
        rate = self.rate_predictor(scaled_c).squeeze(-1)
        return log_prob, rate

    def rate(self, c):
        """Expected number of isolated S2s ``mu(c)`` for each row of ``c``."""
        return self.rate_predictor(self.scale_c_func(c)).squeeze(-1)

    @torch.no_grad()
    def evaluate(self, c, x, combine_rate=True):
        """``log p(u|c)``, plus ``log mu(c)`` if ``combine_rate`` (the log of Eq. 6's summand)."""
        log_pxc, rate = self.forward(x, c)
        if combine_rate:
            log_pxc = log_pxc + torch.log(rate + _EPS)
        return log_pxc

    # -- sampling ----------------------------------------------------------------
    @torch.no_grad()
    def sample_poisson_signal(self, c, batch_size=1000, generator=None):
        """For each row of ``c``: draw ``n ~ Poisson(mu(c))`` then ``n`` feature vectors.

        Returns a list with one [n_i, x_dim] tensor per row of ``c``.
        ``generator`` (a ``torch.Generator``) only controls the Poisson draws;
        seed ``torch.manual_seed`` for fully reproducible samples.
        """
        result = []
        for start in range(0, c.size(0), batch_size):
            result.extend(self._sample_poisson_batch(c[start : start + batch_size], generator))
        return result

    def _sample_poisson_batch(self, c_batch, generator=None):
        scaled_c = self.scale_c_func(c_batch)
        rates = self.rate_predictor(scaled_c).squeeze(-1)
        rates = torch.nan_to_num(rates, nan=0.0, neginf=0.0, posinf=0.0).clamp(min=0)
        n = torch.poisson(rates, generator=generator).to(torch.int64)
        if int(n.sum()) == 0:
            return [torch.empty(0, self._x_dim) for _ in range(len(c_batch))]
        context = torch.repeat_interleave(scaled_c, repeats=n, dim=0)
        samples = self.flow.sample(num_samples=1, context=context).reshape(-1, self._x_dim)
        return list(torch.split(self.unscale_x_func(samples), n.tolist(), dim=0))


class CombinedDEModel(nn.Module):
    """In-drift and out-of-drift models joined at ``drift_threshold`` [ns].

    A feature vector with delay ``<= drift_threshold`` is evaluated with
    ``model_indt`` (its rate and flow), a later one with ``model_outdt``.
    """

    def __init__(self, model_indt, model_outdt, drift_threshold):
        super().__init__()
        self.model_indt = model_indt
        self.model_outdt = model_outdt
        self.drift_threshold = float(drift_threshold)

    @torch.no_grad()
    def evaluate(self, c, x, combine_rate=True):
        """Log score per row, routed to the model of the row's delay-time region."""
        log_score = torch.full((len(x),), float("nan"), dtype=torch.float32)
        mask_indt = x[:, 0] <= self.drift_threshold
        mask_outdt = x[:, 0] > self.drift_threshold
        if mask_indt.any():
            log_score[mask_indt] = self.model_indt.evaluate(
                c[mask_indt], x[mask_indt], combine_rate=combine_rate
            )
        if mask_outdt.any():
            log_score[mask_outdt] = self.model_outdt.evaluate(
                c[mask_outdt], x[mask_outdt], combine_rate=combine_rate
            )
        return log_score

    @torch.no_grad()
    def sample_poisson_signal(self, c, batch_size=1000, generator=None):
        """Poisson-sample isolated S2s for each row of ``c`` from both regions."""
        samples_indt = self.model_indt.sample_poisson_signal(c, batch_size, generator)
        samples_outdt = self.model_outdt.sample_poisson_signal(c, batch_size, generator)
        samples = []
        for s_in, s_out in zip(samples_indt, samples_outdt):
            s = torch.cat(
                [
                    s_in[s_in[:, 0] <= self.drift_threshold],
                    s_out[s_out[:, 0] > self.drift_threshold],
                ],
                dim=0,
            )
            samples.append(s[torch.argsort(s[:, 0])])
        return samples
