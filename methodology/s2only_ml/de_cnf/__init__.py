"""Delayed-electron (DE) model: Poisson rate network + conditional normalizing flow (Sec. II)."""

from .data import (
    DEEventDataset,
    clean_events,
    collate_events,
    load_training_events,
    reject_rate_outliers,
    save_training_events,
    split_by_drift,
    split_by_run_parity,
    standardization,
)
from .io import load_legacy_model, load_model, model_config, save_model
from .loss import batch_loss, trimmed_mean
from .model import CombinedDEModel, ConditionalFlowWithRate
from .score import cnf_scores
from .simulate import physical_mask, simulate_delayed_electrons
from .train import DEFAULT_STAGES, Stage, build_model, check_events, default_architecture, train
