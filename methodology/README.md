Machine-learning background modeling and mitigation
====================================================

This folder documents how the XENONnT ionization-only (S2-only) analysis
models and suppresses its instrumental backgrounds, and contains the
machine-learning code behind it. It accompanies

  * XENON Collaboration, _Data-driven Ionization-only Background Modeling and Mitigation in XENONnT_ (2026) [arXiv link to be added]

which describes the methods used for the search in
[arXiv:2601.11296](https://arxiv.org/abs/2601.11296). Equation, section and
figure numbers in this folder refer to the methodology paper.

The code is a cleaned-up, self-contained version of the analysis code: it
needs only the scientific Python stack (no XENONnT software), it loads the
models trained for the analysis, and it was checked against the analysis
implementation (see [Validation](#validation)). The
detector-specific steps around the models (waveform simulation, salting,
event reconstruction, the field distortion correction map) are described
but not included.


Contents
--------

| Background (paper section) | Model | Code | Documentation |
|---|---|---|---|
| Delayed electrons (Sec. II, App. A) | Conditional normalizing flow + Poisson rate network; CNF score; DE BDT | [`s2only_ml/de_cnf`](s2only_ml/de_cnf), [`s2only_ml/bdt/de_bdt.py`](s2only_ml/bdt/de_bdt.py) | [`docs/de_cnf.md`](docs/de_cnf.md) |
| Accidental electrons (Sec. III) | S2 top-array pattern network and likelihood | [`s2only_ml/s2_pattern`](s2only_ml/s2_pattern) | [`docs/s2_pattern.md`](docs/s2_pattern.md) |
| Wall events (Sec. IV B) | BDT depth regression | [`s2only_ml/bdt/z_regression.py`](s2only_ml/bdt/z_regression.py) | [`docs/boundary_bdts.md`](docs/boundary_bdts.md) |
| Cathode events (Sec. IV C) | BDT classifier | [`s2only_ml/bdt/cathode_bdt.py`](s2only_ml/bdt/cathode_bdt.py) | [`docs/boundary_bdts.md`](docs/boundary_bdts.md) |
| Top-region events (Sec. IV A, App. B) | S2 width selection | [`s2only_ml/selections.py`](s2only_ml/selections.py) | [`docs/boundary_bdts.md`](docs/boundary_bdts.md) |
| Background normalisation (Eqs. 7-9, 15-17) | Sideband counting | [`s2only_ml/background`](s2only_ml/background) | [`docs/analysis_overview.md`](docs/analysis_overview.md) |

Start with [`docs/analysis_overview.md`](docs/analysis_overview.md) for how
the pieces fit together.

```
methodology/
├── README.md
├── pyproject.toml              installable package "s2only-ml"
├── docs/                       how the analysis is done, one page per model
├── s2only_ml/
│   ├── constants.py            the numbers of the ML models and selections, with their meaning
│   ├── selections.py           S2-only ROI, S2 width and S2 pattern selections
│   ├── de_cnf/                 delayed-electron flow: data, model, training, score, simulation, I/O
│   ├── s2_pattern/             S2 pattern network and likelihood (Keras)
│   ├── bdt/                    DE BDT, cathode BDT, depth regression
│   └── background/             sideband normalisation of DE, AE and cathode backgrounds
├── models/                     trained models (see models/README.md)
├── data/                       CNF training events, Kr and radon calibration samples, BDT trial samples (see data/README.md)
├── examples/                   runnable scripts on the released models and samples
├── tools/                      conversion of the analysis models and samples
└── tests/
```


Installation
------------

```bash
cd methodology
pip install -e ".[all]"
```

The extras install only what a part needs: `de-cnf` (PyTorch, nflows),
`pattern` (TensorFlow, Keras 3), `bdt` (scikit-learn, LightGBM) and `test`
(pytest). On macOS, LightGBM needs OpenMP (`brew install libomp`).

Run the tests and an example:

```bash
pytest
python examples/de_cnf_training.py sr0   # delayed-electron flow on its training events
python examples/trial_samples.py sr1     # BDTs and depth regression on the trial samples
python examples/s2_pattern_training.py   # S2 pattern model on the Kr sample ("radon" for the radon sample)
```


Using the trained models
------------------------

The trained models are in [`models/`](models/README.md), one file per
science run (and run parity where the analysis used cross-validation):

```python
from s2only_ml.de_cnf import load_model, cnf_scores
from s2only_ml.bdt import load_classifier, passes_de_bdt

# CNF trained on odd runs, applied to an even run
cnf = load_model("models/de_cnf/de_cnf_sr1_odd.pt")
# candidates: main S2s under the peak-level names (area, x, y, ...), see docs/de_cnf.md
scores = cnf_scores(cnf, candidates, large_s2s, pi_rate=pi_rate)  # pi_rate: photoionisation level of the run

# DE BDT of the run's own parity
bdt, meta = load_classifier("models/de_bdt/de_bdt_sr1_even.npz")
keep = passes_de_bdt(bdt, events, meta["threshold"])
```

```python
from s2only_ml.s2_pattern import load_model, likelihood_model

net, _ = load_model("models/s2_pattern/s2_pattern_sr1.npz", "models/s2_pattern/optical_map.npz")
loss, chi2_over_ntop = likelihood_model(net).predict({"xx": xy, "yy": top_pattern})
```

See [`models/README.md`](models/README.md) for the file list, formats and
checks. [`data/README.md`](data/README.md) has the training events of the
delayed-electron flow, Kr-83m and radon calibration samples for the S2
pattern model, and small trial samples to run the BDT and depth-regression
training (subsets for trying the code, not the training samples).


Conventions
-----------

* Units: times and widths in ns, areas in PE (photoelectrons), positions in cm.
  The depth regression takes widths in µs (converted internally).
* Event fields follow the XENONnT event-level names: `s2_area`,
  `s2_range_50p_area` (w50 = t75 - t25), `s2_range_90p_area` (w90 = t95 - t5),
  `s2_rise_time` (t50 - t10), `cs2_wo_elifecorr` (cS2), `s2_x`, `s2_y`, ...
  The CNF takes the peak-level names of the same quantities (`area`, `x`,
  `y`, ...; see [`docs/de_cnf.md`](docs/de_cnf.md)).
* Science runs are `"sr0"`, `"sr1"`, `"sr2"`. Run parity is the parity of
  the run number; time parity (`time // 10 % 2`) splits training and test
  events inside one sample.
* The numbers of the models and selections (thresholds, ranges,
  hyperparameters) are in [`s2only_ml/constants.py`](s2only_ml/constants.py)
  with a comment and the paper reference.


Validation
----------

* `pytest` runs the tests on the released models and samples: shapes and
  units, train/load round trips, short trainings on the released samples,
  and closed-form checks
  of the likelihood, weights and sideband formulas.
* While preparing the release, the code was compared with the analysis
  implementation on the same inputs: the flow model (weights load
  unchanged; identical log-likelihood, loss, rate and seeded sampling), the
  selection of the flow's training events (identical events and
  standardisation on the released training events of every science run), the
  S2 pattern network (the same light fractions, loss and chi2 as the SR0
  and SR1 processing models to float32 precision on Kr and radon
  calibration S2s, SR0 with `pe_floor=1e-3`), the BDT sample
  weights and parity splits, the released BDTs against the scores and
  decisions stored by the processing, and the AE and cathode normalisation formulas
  including the toy Monte Carlo of the cathode uncertainty.
* Where the analysis code had several versions, the code follows the one
  behind the released models: CNF rate network of 8 (SR0, SR1) or 32 (SR2)
  hidden units; cathode BDT test fraction 0.2 of the recorded training run.
  Retraining cannot be bit-identical: the analysis shuffled the BDT training
  rows and the CNF test events without a seed, the released CNF training
  events differ slightly from those of the released flows
  ([`data/README.md`](data/README.md#training-events-of-the-delayed-electron-flow)),
  and the DE BDT threshold here
  is a quantile instead of an interpolation on a grid (≤ 4 × 10⁻⁵). The S2
  pattern training follows the Kr training notebook; the SR0 model was
  trained with another recipe, and the released calibration samples are
  not known to be the ones the released models were trained on
  ([`docs/s2_pattern.md`](docs/s2_pattern.md#training)).


Citation
--------

If you use this code or the models, please cite the methodology paper and
the S2-only search ([arXiv:2601.11296](https://arxiv.org/abs/2601.11296)).
