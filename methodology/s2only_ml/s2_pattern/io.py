"""Load and save the S2 pattern model as NumPy files.

* optical map (one file, shared by the models): ``csys`` [n_grid, 2] grid of
  the simulated optical map (cm) and ``vmap`` [n_grid, 253] its values for
  the 253 top PMTs (NaN for PMTs no model uses);
* model (one file per science run): ``alive_pmt_mask`` [253],
  ``pmt_positions`` [n_active, 2] (cm), the network weights ``weight_0 ...
  weight_12`` in the order of ``model.get_weights()`` (five (kernel, bias)
  pairs of the convolutions, then ``i0``, ``sigma`` and ``power``), and
  ``metadata``: JSON with the likelihood settings ``dpe_variance`` and
  ``pe_floor``, the architecture (``conv_channels``, ``tpc_radius``,
  ``n_neighbors``) and any other information.
"""

import json

import keras
import numpy as np

from ..constants import N_TOP_PMTS
from ..npz import npz_path
from .model import build_model


def save_optical_map(path, csys, vmap, alive_pmt_mask=None):
    """Write the optical map; ``vmap`` covers all 253 PMTs, or the PMTs of ``alive_pmt_mask``."""
    vmap = np.asarray(vmap, dtype=np.float32)
    if alive_pmt_mask is not None:
        full = np.full((len(vmap), N_TOP_PMTS), np.nan, dtype=np.float32)
        full[:, np.asarray(alive_pmt_mask, dtype=bool)] = vmap
        vmap = full
    if vmap.shape[1] != N_TOP_PMTS:
        raise ValueError(f"vmap must have {N_TOP_PMTS} columns or come with alive_pmt_mask")
    np.savez_compressed(npz_path(path), csys=np.asarray(csys, dtype=np.float32), vmap=vmap)


def load_optical_map(path):
    """``{"csys": [n_grid, 2], "vmap": [n_grid, 253]}``."""
    with np.load(npz_path(path), allow_pickle=False) as data:
        return {"csys": data["csys"], "vmap": data["vmap"]}


def save_model(path, model, **metadata):
    """Write the PMT layout, weights and likelihood settings of ``model`` (see module docstring)."""
    likelihood = model.get_layer("Likelihood")
    convs = [layer for layer in model.layers if isinstance(layer, keras.layers.Conv1D)]
    meta = {
        "dpe_variance": likelihood.dpe_variance,
        "pe_floor": likelihood.pe_floor,
        "conv_channels": [layer.filters for layer in convs[:-1]],
        "tpc_radius": model.get_layer("adv_coord_transform").tpc_radius,
        "n_neighbors": model.get_layer("infermc").k,
        **metadata,
    }
    weights = {f"weight_{i}": w for i, w in enumerate(model.get_weights())}
    np.savez_compressed(
        npz_path(path),
        alive_pmt_mask=model.get_layer("Kill_dead_pmt").alive_mask,
        pmt_positions=model.get_layer("adv_coord_transform").pmt_positions,
        metadata=np.array(json.dumps(meta)),
        **weights,
    )


def load_model(path, optical_map_path, **kwargs):
    """Build the model of ``path`` with the optical map of ``optical_map_path``.

    The settings stored in the file (``dpe_variance``, ``pe_floor``,
    ``conv_channels``, ``tpc_radius``, ``n_neighbors``) are used unless given
    in ``kwargs``; ``kwargs`` go to
    :func:`~s2only_ml.s2_pattern.model.build_model`. Every weight shape is
    checked. Returns ``(model, metadata)``.
    """
    with np.load(npz_path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        alive = data["alive_pmt_mask"]
        positions = data["pmt_positions"]
        weights = [data[f"weight_{i}"] for i in range(sum(k.startswith("weight_") for k in data.files))]
    optical_map = load_optical_map(optical_map_path)
    vmap = optical_map["vmap"][:, alive]
    if np.isnan(vmap).any():
        raise ValueError(f"{optical_map_path} has no map for some active PMTs of {path}")
    settings = {k: meta[k] for k in ("dpe_variance", "pe_floor", "conv_channels", "tpc_radius", "n_neighbors")
                if k in meta}
    model = build_model(positions, alive, optical_map["csys"], vmap, **{**settings, **kwargs})
    expected = [tuple(w.shape) for w in model.get_weights()]
    found = [tuple(w.shape) for w in weights]
    if expected != found:
        raise ValueError(f"Weight shapes do not match the model: expected {expected}, found {found}")
    model.set_weights(weights)
    return model, meta
