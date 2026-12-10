Samples
=======

Three kinds of files:

* **`de_cnf/`: the training events of the delayed-electron flow**, all of
  them, as stored by the analysis (science data).
* **`s2_pattern/`: two calibration samples for the S2 pattern model**
  (calibration data): 5,740 Kr-83m S2s from 10 SR0 runs, and 41,810 radon
  S2s. They are for running the training and checking the released models
  on real S2s. The Kr sample is not the one of the Kr training notebook
  (10⁶ Kr S2s); whether the radon S2s are among those that trained the SR0
  model is not recorded, and the file lacks the depth and width needed to
  redo its selection (see [`docs/s2_pattern.md`](../docs/s2_pattern.md#training)).
* **`de_bdt/`, `cathode_bdt/`, `z_regression/`: trial samples.** Each is a
  random subset of 40,000 events per class (100,000 for the depth
  regression) of the simulated samples of the analysis, which are 3 to 80
  times larger. Models retrained on them run through the same steps but
  differ from the released models in [`models/`](../models/README.md); use
  the released models for anything quantitative.

Units: ns, PE, cm. The trial and calibration samples are NumPy `.npz`
files with one array per field (one entry per event); load them with
`dict(np.load(path))`.

| Path | Content | Rows | Size | Used by |
|---|---|---|---|---|
| `de_cnf/training_events_{sr}.npz` | Large S2s of the selected science runs with the S2s after them, before the outlier rejection and cleaning (see below) | 30,786 / 17,166 / 54,248 large S2s with 278,715 / 783,003 / 456,082 S2s | 11 / 30 / 18 MB | `de_cnf.load_training_events`, then [`docs/de_cnf.md`](../docs/de_cnf.md#training-sample) |
| `s2_pattern/kr83m_sr0.npz` | Kr-83m calibration S2s with their reconstructed position and top-array pattern, 10 SR0 runs of 11 August 2021 | 5,740 | 5.4 MB | `s2_pattern.train`, `s2_pattern.likelihood_model`, [`docs/s2_pattern.md`](../docs/s2_pattern.md#training) |
| `s2_pattern/radon_calibration.npz` | Radon calibration S2s with their reconstructed position and top-array pattern, one hour of 26 June 2021 (no run numbers stored) | 41,810 | 40 MB | (same) |
| `de_bdt/de_bdt_trial_{sr}.npz` | Simulated signal S2s (`label` 1) and CNF-simulated delayed electrons (`label` 0), both injected into science runs | 80,000 per SR: 40,000 signal, 40,000 background | 2.2 MB each | `bdt.train_de_bdt`, `bdt.passes_de_bdt` |
| `cathode_bdt/cathode_bdt_trial_{sr}.npz` | Waveform simulation of S2s from the drift region (`label` 1) and of cathode-electrode events (`label` 0) | 80,000 per SR: 40,000 signal, 40,000 background | 1.8 MB each | `bdt.train_cathode_bdt`, `bdt.passes_cathode_bdt` |
| `z_regression/z_trial.npz` | Waveform simulation with true depth, volume extended below the cathode | 100,000 | 2.1 MB | `bdt.calibrate_true_depth`, `bdt.train_z_regressor`, `bdt.predict_z` |

Fields:

* `de_bdt`: `time`, `run_id`, `label`, `s2_area`, `s2_range_50p_area`,
  `s2_range_90p_area`, `s2_rise_time`, `cs2_wo_elifecorr`, `s2_cnf_score`,
  and `cut_bdt_de`, the DE BDT decision stored by the analysis processing
  (to check the released models).
* `cathode_bdt`: `time`, `label`, the four waveform fields, `z_naive` (depth
  from the S1-S2 drift time).
* `s2_pattern`: every field of the analysis file: `run_id` (Kr only),
  `time`, `endtime`, `event_number`, `s2_area`, `alt_s2_area`, `cs1`,
  `cs2`, `s2_x`, `s2_y` (reconstructed S2 position, the model input),
  `x`, `y` (event position after the field distortion correction), and
  `top_pattern` [n, 253], the PE of each top-array channel
  (`s2_area_per_channel[:253]`, dead channels included; the model ignores
  them). `cs2` and `alt_s2_area` are NaN where the analysis left them
  undefined.
* `z_regression`: the four waveform fields, `z_truth`, and `z`, the
  event-level reconstructed depth after the field distortion correction,
  which the analysis calibrated on (it equals `z_naive`, the depth from the
  drift time, in this simulation). `z` is NaN for 21,506 events, mostly
  small S2s, that have no reconstructed event depth in the simulation:
  `calibrate_true_depth` leaves them out of its medians, as the analysis
  histograms did, and the regression still trains on them (its target
  comes from `z_truth`).

How the events were selected:

* **DE BDT**: the selection of the DE BDT training: S2 < 1000 PE, w50 >
  4 µs, at most one competing S2 (SR2: counted before the main S2 only), and the
  analysis quality selections, without the ROI selections (S2, cS2,
  width), the pre-S2 junk selection and the two BDT selections. The quality
  selections are taken from the flags stored in the processed files.
  With these events, the released DE BDTs keep 90% of the signal, as
  designed.
* **Cathode BDT**: the preselection of the training (100 < S2 < 1000 PE,
  -150 < z_naive < 0 cm; `train_cathode_bdt` adds S2 > 120 PE for SR2),
  only events with odd `time // 10`, the half the analysis trained and
  tested on, and for the SR2 cathode events the first 8 × 10⁶ simulated
  events, as in its training.
* **Depth regression**: no selection.
* **Calibration samples**: as stored by the analysis. The Kr events are
  the Kr-83m population (cS1 265-498 PE, cS2 4,100-13,500 PE, S2
  4,160-15,100 PE, r < 58 cm). The radon S2s span 11 PE to 1.1 × 10⁷ PE
  (median 1.3 × 10⁵ PE), 3,614 of them reconstructed beyond 60 cm; the
  example and the tests take 100 PE < S2 < 10⁶ PE, the range of the SR0
  training. Both converted by
  [`tools/convert_pattern_sample.py`](../tools/convert_pattern_sample.py),
  which keeps every field (top-array channels only) and checks the
  written file against the original.

Training on a trial sample, one DE BDT per run parity:

```python
import numpy as np
from s2only_ml.bdt import train_de_bdt

d = dict(np.load("data/de_bdt/de_bdt_trial_sr1.npz"))
odd_runs = d["run_id"] % 2 == 1
signal = {k: v[(d["label"] == 1) & odd_runs] for k, v in d.items()}
background = {k: v[(d["label"] == 0) & odd_runs] for k, v in d.items()}
result = train_de_bdt(signal, background)
```


Training events of the delayed-electron flow
--------------------------------------------

Each file holds N large S2s in the arrays below.
`de_cnf.load_training_events(path)` returns them as a list of N dicts, one
per large S2, with `c` of shape (4,), `x` of shape (n, 11), and `n` and
`run_id` as integers; `de_cnf.save_training_events` writes such a list.

| Key in the file | Shape | Content |
|---|---|---|
| `c` | [N, 4] | large S2 area [PE], x, y [cm], photoionisation level of the run |
| `n` | [N] | number of rows of `x` for each large S2 (before any selection) |
| `run_id` | [N] | run number |
| `x` | [Σn, 11] | all S2s (10-1000 PE, w50 > 4 µs, with a reconstructed position) starting within 1 s after the end of each large S2, in order: the 9 features of `CNF_FEATURE_FIELDS`, then, for the largest S1 overlapping [S2 start − 2.452 ms, S2 end], the S2 start minus its start [ns] and its area [PE] (−1 and NaN if none), used only by `clean_events` |

Origin: the analysis file `training_events.npy` of each science run, the
per-run files of the selected runs put together (for SR0 the copy with run
numbers, 4,041 runs; another SR0 copy has no run numbers and 927 more large
S2s), converted by
[`tools/convert_cnf_training_events.py`](../tools/convert_cnf_training_events.py).
It adds the photoionisation level of each run from the analysis run table
to `c`, as the training code does, and stores the numbers as float32; this
changes none of the selections of the training. The released steps
(`reject_rate_outliers`, `clean_events`, `split_by_drift`,
`standardization`) give the same events and standardisation as the
analysis code on the original files, for every science run and parity.

These files are close to, but not exactly, the events that trained the
released flows. The feature means stored in each released model differ
from those of these files by at most 0.03 (SR0, SR1) and 0.12 (SR2)
standard deviations, and the feature widths by at most 1.4% (SR0), 3.2%
(SR1) and 14% (SR2), except for the photoionisation level: its mean over
the training events is lower in the current run table than in the models,
by 4% (SR0), 1-2% (SR1) and 22-24% (SR2), and its width differs by up to
16%. Retraining on these files gives
flows close to the released ones, not the same.

[`examples/de_cnf_training.py`](../examples/de_cnf_training.py) runs the
selection and a short training on them and compares with the released
model.
