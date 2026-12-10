Trained models
==============

The models used in the analysis, converted to files that load with this
package and need no unpickling. `sr` is `sr0`, `sr1` or `sr2`; `parity`
is `odd` or `even`.

| Path | Model | Files | Size | Load with |
|---|---|---|---|---|
| `de_cnf/de_cnf_{sr}_{parity}.pt` | Delayed-electron flow + rate network (in- and out-of-drift models combined), trained on `{parity}` runs | 6 | 1.1 MB | `s2only_ml.de_cnf.load_model` |
| `de_bdt/de_bdt_{sr}_{parity}.npz` | DE BDT applied to `{parity}` runs | 6 | 2.4 MB | `s2only_ml.bdt.load_classifier` |
| `cathode_bdt/cathode_bdt_{sr}.npz` | Cathode BDT | 3 | 0.1 MB | `s2only_ml.bdt.load_classifier` |
| `z_regression/z_regression.txt` | Depth regression (all science runs) | 1 | 8.9 MB | `lightgbm.Booster(model_file=...)` |
| `s2_pattern/s2_pattern_{sr}.npz` | S2 pattern network: active PMTs, PMT positions, weights, likelihood settings (SR0 and SR1) | 2 | 0.1 MB | `s2only_ml.s2_pattern.load_model` |
| `s2_pattern/optical_map.npz` | Simulated optical map of the top array, shared by both pattern models | 1 | 17 MB | (same) |

```python
from s2only_ml.bdt import load_classifier, passes_cathode_bdt
from s2only_ml.s2_pattern import load_model, likelihood_model

bdt, meta = load_classifier("models/cathode_bdt/cathode_bdt_sr1.npz")
keep = passes_cathode_bdt(bdt, events, meta["threshold"])

net, _ = load_model("models/s2_pattern/s2_pattern_sr0.npz", "models/s2_pattern/optical_map.npz")
loss, chi2_over_ntop = likelihood_model(net).predict({"xx": xy, "yy": top_pattern})
```

Which model to use for a run:

* **CNF score / DE simulation**: the model trained on the *other* parity
  (`de_cnf_sr1_odd.pt` for an even SR1 run).
* **DE BDT**: the model of the run's *own* parity; its CNF score inputs
  came from the other-parity flow.
* **Cathode BDT, S2 pattern model**: one per science run. The SR2 pattern
  network has a different architecture and is not included.
* **Depth regression**: one model for all science runs.


Formats
-------

* `.pt` (PyTorch): a dict with the network configuration and `state_dict`s,
  no pickled classes; it loads with `torch.load(..., weights_only=True)`.
* BDT `.npz`: the trees of the scikit-learn `HistGradientBoostingClassifier`
  as arrays (split feature, threshold, side of missing values, children,
  leaf values) and a JSON `metadata` entry with the input features in
  order, the selection `threshold` of the analysis (cathode BDT: also the
  `sideband_threshold` at 80% signal acceptance), the scikit-learn version
  that trained it and the source file. `TreeEnsemble.predict_proba` needs
  only NumPy and SciPy and gives the same probabilities as the classifier,
  whatever the installed scikit-learn version.
* `.txt` (LightGBM text model): inputs `(s2_area [PE], w50, w90, t_rise [µs])`,
  output -sqrt(-z) with z in cm; `s2only_ml.bdt.predict_z` does the
  conversion and clipping.
* Pattern `.npz`: see [`docs/s2_pattern.md`](../docs/s2_pattern.md#model-files).
  The model file stores the likelihood settings of its processing: c_dpe =
  1.2 for both, and for SR0 a floor of 10⁻³ PE on λ and k.


Checks
------

All files were converted from the analysis files with
[`tools/convert_legacy_models.py`](../tools/convert_legacy_models.py),
which reloads every written file and compares it with the original:

* DE CNF: identical log-likelihood scores to the pickled analysis models
  used in processing.
* BDTs: converted with the scikit-learn version that trained them (1.2.2
  for SR0 and SR1, 1.6.1 for SR2). The probabilities agree with the
  original classifiers to 2 × 10⁻¹⁶ on 20,000 rows per model spanning all
  split thresholds. On simulated events of all three science runs, the
  released files reproduce the cathode BDT scores (to 2 × 10⁻¹⁶) and the
  DE BDT decisions (all of them) stored by the analysis processing.
* Depth regression: the analysis booster written as text; identical
  predictions after reloading.
* S2 pattern: both outputs of the likelihood layer (loss term and
  χ²_pat/N_top) agree with the SR0 and SR1 processing models to 4 × 10⁻⁶
  (float32 precision) on the released Kr S2s, and to 1.1 × 10⁻⁴ on
  35,000 S2s of the released radon sample (100 PE to 10⁶ PE, r < 60 cm). Without
  the SR0 floor on λ and k they would not.
