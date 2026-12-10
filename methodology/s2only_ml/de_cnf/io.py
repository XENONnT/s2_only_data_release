"""Save and load delayed-electron models.

Released models use a *portable* file: a ``torch.save`` of a plain dict with
the architecture and the ``state_dict``. It loads with
``torch.load(..., weights_only=True)``, so no code is executed on loading.

:func:`load_legacy_model` reads the fully pickled models written by the
original analysis code and is meant for converting them once
(see ``methodology/tools/convert_legacy_models.py``). Only use it on files
you trust: unpickling can execute arbitrary code.
"""

import pickle
import types

import torch
from nflows.transforms import MaskedAffineAutoregressiveTransform

from .model import CombinedDEModel, ConditionalFlowWithRate

FORMAT = "s2only-de-cnf-v1"


def model_config(model):
    """Architecture of a :class:`ConditionalFlowWithRate`, read from the module itself."""
    made = [
        t for t in model.flow._transform._transforms
        if isinstance(t, MaskedAffineAutoregressiveTransform)
    ]
    return dict(
        x_dim=model._x_dim,
        c_dim=model._c_dim,
        flow_hidden=made[0].autoregressive_net.initial_layer.out_features,
        flow_layers=len(made),
        rate_hidden=model.rate_predictor[0].out_features,
        x0_cut_off=float(model.x0_cut_off),
        x4_cut_off=float(model.x4_cut_off),
    )


def _to_payload(model):
    return {"config": model_config(model), "state_dict": model.state_dict()}


def _from_payload(payload):
    config = dict(payload["config"])
    x_dim, c_dim = config["x_dim"], config["c_dim"]
    model = ConditionalFlowWithRate(
        mean_x=[0.0] * x_dim,
        scale_x=[1.0] * x_dim,
        mean_c=[0.0] * c_dim,
        scale_c=[1.0] * c_dim,
        **config,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def save_model(model, path, metadata=None):
    """Write a :class:`ConditionalFlowWithRate` or :class:`CombinedDEModel` to ``path``."""
    if isinstance(model, CombinedDEModel):
        payload = {
            "kind": "combined",
            "drift_threshold": model.drift_threshold,
            "indt": _to_payload(model.model_indt),
            "outdt": _to_payload(model.model_outdt),
        }
    elif isinstance(model, ConditionalFlowWithRate):
        payload = {"kind": "single", **_to_payload(model)}
    else:
        raise TypeError(f"Cannot save {type(model).__name__}")
    payload["format"] = FORMAT
    payload["metadata"] = dict(metadata or {})
    torch.save(payload, path)


def load_model(path):
    """Load a model written by :func:`save_model`."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    if payload["kind"] == "combined":
        return CombinedDEModel(
            _from_payload(payload["indt"]),
            _from_payload(payload["outdt"]),
            drift_threshold=payload["drift_threshold"],
        )
    return _from_payload(payload)


# -- legacy pickles -----------------------------------------------------------
_LEGACY_CLASSES = {
    "CNFWithRate": ConditionalFlowWithRate,
    "CombinedCNFWithRate": CombinedDEModel,
}


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.endswith("cnf_model") and name in _LEGACY_CLASSES:
            return _LEGACY_CLASSES[name]
        return super().find_class(module, name)


# ``torch.load`` takes a pickle module: ``pickle`` with the unpickler above.
_legacy_pickle = types.SimpleNamespace(**{**vars(pickle), "Unpickler": _LegacyUnpickler})


def load_legacy_model(path):
    """Load a model pickled by the original analysis code, without that code.

    The pickled ``CNFWithRate`` and ``CombinedCNFWithRate`` objects are mapped
    onto :class:`ConditionalFlowWithRate` and :class:`CombinedDEModel`, which
    keep the same attribute names. Only use on trusted files.
    """
    model = torch.load(
        path, map_location="cpu", weights_only=False, pickle_module=_legacy_pickle
    )
    model.eval()
    return model
