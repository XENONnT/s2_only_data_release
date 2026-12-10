Delayed electrons: conditional normalizing flow, CNF score and DE BDT
====================================================================

Paper: Sec. II and Appendix A. Code: [`s2only_ml/de_cnf`](../s2only_ml/de_cnf),
[`s2only_ml/bdt/de_bdt.py`](../s2only_ml/bdt/de_bdt.py).
Example: [`examples/de_cnf_training.py`](../examples/de_cnf_training.py), on the released
training events ([`data/README.md`](../data/README.md#training-events-of-the-delayed-electron-flow)).

A large S2 (≥ 10⁴ PE) is followed for up to about 1 s by isolated
few-electron S2s (delayed electrons, DEs). The model learns, for each large
S2, how many DEs follow it and the joint distribution of their properties.
It is used three ways: a per-event *CNF score* for mitigation, a *DE
simulation* for the background template, and a *DE BDT* that combines the
score with the waveform.


Training sample
---------------

One training entry is one large S2 and the isolated S2s after it
([`data.py`](../s2only_ml/de_cnf/data.py)):

```python
{"c": [A_p, x_p, y_p, r_PI],          # condition, Eq. (1)
 "x": [[dt, A_s, x_s, y_s, w50, w90, t_rise, aft, chi2_pat/N_top], ...],  # Eq. (2), one row per isolated S2
 "n": number_of_rows,
 "run_id": run_number}
```

* Large S2s come from quiet periods: S2s above 10⁴ PE with no other S2
  above 10⁴ PE from 0.3 s before to 1 s after them. `r_PI` is the
  photoionisation level of the run (one number per run). Only runs of the
  analysis run selection with a measured photoionisation level are used.
* The raw rows are all S2s with 10 < A_s < 1000 PE, w50 > 4 µs and a
  reconstructed position that start within 1 s after the end of the large
  S2.
* `dt` is the start time of the isolated S2 minus the start time of the large
  S2 [ns]; all features are uncorrected peak quantities (`aft` is the peak
  area fraction top, not the cS2 one); the widths and rise time are in ns;
  the last feature is the S2 pattern statistic of
  [`s2_pattern.md`](s2_pattern.md) (for SR2 from the SR2 pattern network,
  which is not included).
* `reject_rate_outliers`: drop large S2s followed by an anomalously high
  number of S2s (hot spots), counting the raw rows and treating each run
  parity separately. SR0: n < 60 and n < 0.9 × 10⁻⁴ A_p + 5; SR1 and SR2:
  n below the 95th percentile in bins of A_p.
* `clean_events`: drop isolated S2s with no pattern statistic or with area
  ≤ 70 PE; later than the maximum drift time (2.2 ms), also drop those whose
  S1 is above 5 PE or started more than 1.8 ms before the S2. The S1 is the
  largest S1 overlapping [S2 start − 2.452 ms, S2 end]; raw samples carry the
  S2 start minus its start (−1 if none) and its area (NaN if none) as
  columns 9 and 10, which `clean_events` requires.
* `split_by_drift`: one sample with dt ≤ t_split (*in drift*) and one with
  dt > t_split (*out of drift*), t_split = 2.2 ms (SR0) or 4.4 ms (SR1, SR2).
  Every large S2 stays in both samples, possibly with n = 0, so each rate
  network sees the large S2s without DEs too.
* `split_by_run_parity`: odd and even runs.

`save_training_events` / `load_training_events` read and write this
structure as a single `.npz` file. The training events of the analysis are
released in this format, `data/de_cnf/training_events_{sr}.npz`.


Model
-----

[`model.py`](../s2only_ml/de_cnf/model.py): `ConditionalFlowWithRate`, one per
science run × {in, out of drift} × {odd, even}.

* **Preprocessing**: `log10(dt - x0)` with x0 = 0 (in drift) or t_split
  (out of drift), `log10(w50 - 4 µs)`, and standardisation (training-sample
  mean and standard deviation) of all other features and of the condition.
  The log transforms keep samples above the physical lower bounds.
* **Flow** p(u | c), Eq. (4): standard normal base and K blocks of
  `ReversePermutation → MaskedAffineAutoregressiveTransform` (nflows, two
  residual blocks with H hidden units, conditioned on c).
* **Rate** μ(c), Eq. (3): `Linear(4, M) → ReLU → Linear(M, 1) → Softplus`
  with M = 8 (SR0, SR1) or 32 (SR2).
* **Size** (`default_architecture`): H = 13, or 8 if 2 (9 + 4) H > 0.1 N_iso
  (N_iso < 3380 isolated S2s); K = 4 if N_iso < 2 × 10⁴, else 5. The
  released models have H = 13, K = 5 in drift and H = 8 (SR0, SR1) or 13
  (SR2), K = 4 out of drift.

`CombinedDEModel` joins the in- and out-of-drift models of one parity: a
feature vector is evaluated with the rate and flow of its dt region.

log p(u | c) is the flow density of the *preprocessed* features; the
Jacobian of the preprocessing is not included.


Training
--------

[`loss.py`](../s2only_ml/de_cnf/loss.py), [`train.py`](../s2only_ml/de_cnf/train.py).
The loss is minus Eq. (5) in two parts, the Poisson term over the large S2s
and the flow log-density over the isolated S2s of a batch. Each is a
trimmed mean over the sorted entries [int(0.01 n), int(0.99 n)).

| Stage | Trained | Epochs | Learning rate | Gradient clip |
|---|---|---|---|---|
| `poisson` | rate network | 30 | 1 × 10⁻² | 10 |
| `full` | rate network and flow | 150 | 2 × 10⁻² | 3 |

Both stages use AdamW and batches of 512 large S2s (batches without any
isolated S2 are skipped), and halve the learning rate when the test loss
has not improved by more than 10⁻⁴ (relative) for 9 epochs in a row. The
test sample is the same drift region from runs of the other parity; it is
not used for the gradient updates, only for this schedule.

```python
from s2only_ml.constants import CNF_DRIFT_SPLIT_NS
from s2only_ml.de_cnf import *

split = CNF_DRIFT_SPLIT_NS["sr1"]
odd, even = split_by_run_parity(load_training_events("data/de_cnf/training_events_sr1.npz"))
odd, even = (clean_events(reject_rate_outliers(e, "sr1")) for e in (odd, even))
for x0, pick in ((0.0, 0), (split, 1)):                     # in drift, out of drift
    train_ev, test_ev = split_by_drift(odd, split)[pick], split_by_drift(even, split)[pick]
    model = build_model(train_ev, x0_cut_off=x0, sr="sr1")
    history = train(model, train_ev, test_ev)
```

On the released training events, each released model predicts the number
of S2s after the large S2s of the other run parity within 2.5% in drift.
Out of drift, where 95-96% of the large S2s have fewer than two S2s, it
predicts 66-78% of them: the 1% trimmed mean of the Poisson term drops the
large S2s with the most S2s (a constant rate fitted this way is 0.59 (SR0)
and 0.65 (SR1) of the mean number). The DE templates are normalised in the
sideband ([`analysis_overview.md`](analysis_overview.md)).

Validation (paper Fig. 3) compares simulated and observed DEs in slices of
the large-S2 area: delay time, rate versus large-S2 area, position offset,
area and w50. The notebook that makes it uses the SR0 model trained on odd
runs and the in-drift events of the odd runs, i.e. the runs the model was
trained on.


CNF score
---------

[`score.py`](../s2only_ml/de_cnf/score.py), Eq. (6):

    s_CNF = max over large S2s p with 0 < t_cand - t_p < 1 s of  μ(c_p) p(u | c_p)

with the combined model of the other run parity; μ and p are those of the
dt region of the candidate relative to p.

* **Inputs**: the candidates are the main S2s of the events, with the same
  uncorrected quantities as the training features, under the peak-level
  names of `CNF_FEATURE_FIELDS`: a mapping with `time`, `area`, `x`, `y`,
  `range_50p_area`, `range_90p_area`, `rise_time`, `area_fraction_top` and
  `pattern_chi2`, filled from the event fields `s2_area`, `s2_x`, `s2_y`,
  `s2_range_50p_area`, `s2_range_90p_area`, `s2_rise_time`,
  `s2_area_fraction_top` and `s2_neural_2llh`. The large S2s need `time`,
  `area`, `x`, `y` and, optionally, `endtime`. The large S2s are the S2 peaks (peak type 2 only) of
  the run; those of at least 10⁴ PE that start before the candidate and end
  less than 1 s before it (with `endtime` given; otherwise start) enter.
  Give times as integers (ns). The analysis used the candidate's centre
  time as t_cand; the training delays are start-to-start.
* **Special values**: the score is 0 for candidates of at least 1000 PE or
  with a NaN area, and without a large S2 in the window (large S2s with a
  NaN area never enter). It is NaN if another candidate feature is NaN, if
  w50 < 4 µs, or if a large S2 in the window has a NaN position.

`cnf_scores` also returns the delay, area and distance of the large S2 that
gives the maximum.


DE simulation
-------------

[`simulate.py`](../s2only_ml/de_cnf/simulate.py). For each large S2 of a
science run, draw n ~ Poisson(μ(c)) and n feature vectors from the flow;
the absolute time is the large-S2 time plus the sampled delay. Samples with
non-positive widths or pattern statistic, area fraction top outside (0, 1)
or delay outside (0, 1 s) are removed, and only S2s of 100-1000 PE later than
the drift split are kept. The drift split equals the length of the time
veto (no large S1 or S2 within one (SR0) or two (SR1, SR2) maximum drift
times before the event), so earlier DEs would be removed by the veto
anyway.

In the analysis, these samples were then "salted" into the science data at
peak level, so that the DE template includes the event selections. That
step uses XENONnT software and is not included:

* each sample becomes an S2 peak with start time t (in integer ns),
  centre time t + clip(w50, 100 ns, 0.1 s) and end time
  t + clip(w90, 200 ns, 0.1 s), and the sampled area, position, widths,
  rise time, area fraction top and pattern statistic;
* the real S2 peaks of 100-1000 PE with w50 > 4 µs are removed from the
  run, and the simulated peaks passing the same selection are added;
* the peak-level ambience, shadow and time-veto quantities, the event
  building and the event-level quantities are then recomputed;
* simulated peaks carry `n_channels` = `length` = 2025, which tags them in
  the salted data. The CNF score of a salted DE therefore uses t + w50 as
  its centre time.


DE BDT
------

[`bdt/de_bdt.py`](../s2only_ml/bdt/de_bdt.py), Appendix A. A
`HistGradientBoostingClassifier` on
`(s2_area, s2_range_50p_area, s2_range_90p_area, s2_rise_time, s2_cnf_score)`
separates salted simulated signal (label 1) from salted CNF DEs (label 0).

* Training events: S2 < 1000 PE, w50 > 4 µs, at most one competing S2
  (SR2: counted before the main S2), and the analysis quality selections
  except the ROI selections in S2, cS2 and width (the S1 veto stays), the
  pre-S2-junk and both BDT selections.
* One BDT per science run and run parity, trained on that parity's events
  (select them by `run_id` before calling `train_de_bdt`), whose CNF scores
  come from the other-parity flow. Events with odd `time // 10` train, the
  rest test.
* Both classes are weighted to a flat S2 area spectrum in 100-500 PE (100
  bins; events below 100 PE take the weight of the first bin, above 500 PE
  that of the last); `class_weight="balanced"`.
* Threshold: 90% acceptance of all test signal events (S2 < 1000 PE, not
  only the ROI). The analysis thresholds are
  in `DE_BDT_THRESHOLD`; the selection keeps events above it and events
  with a NaN input.
* Hyperparameters: `DE_BDT_PARAMS` in [`constants.py`](../s2only_ml/constants.py).

The DE background template and its normalisation are in
[`analysis_overview.md`](analysis_overview.md#4-background-model).
