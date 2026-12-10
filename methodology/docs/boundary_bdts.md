Events from the detector boundaries: top region, wall and cathode
=================================================================

Paper: Sec. IV and Appendices B-C. Code:
[`s2only_ml/selections.py`](../s2only_ml/selections.py),
[`s2only_ml/bdt`](../s2only_ml/bdt).
Example: [`examples/trial_samples.py`](../examples/trial_samples.py), on the trial samples in [`data/`](../data/README.md).

Radioactivity on the electrodes, the PTFE walls and the PMTs produces events
whose S1 or S2 is lost or misreconstructed, so they enter the S2-only
sample. Without an S1 the depth is unknown, but the S2 waveform carries it:
electrons drifting from deeper diffuse longer and give wider S2s
(w ≈ sqrt(2 D_L t / v_d² + w₀²)). All boundary selections are built on the
waveform features `(s2_area, w50, w90, t_rise)`.


Top region (Sec. IV A, App. B)
------------------------------

Events from the gate, the top screening wires and the top PMTs have almost
no drift and give narrow S2s. They are removed without ML:

* w50 > 4 µs (`S2_WIDTH_MIN_NS`, part of `passes_width_roi`);
* no peak below 10 PE 1-70 µs before the S2 centre time (gas drift time);
* cS2 area fraction top between a lower and an upper limit, each
  a + b/√cS2 + c·cS2 with cS2 without electron-lifetime correction and
  parameters per science run (rejects events in the gas).

These data-quality selections are not part of this package. The paper
estimates the residual top-region background below O(10) events per
tonne-year and neglects it.


Wall: depth regression and fiducial volume (Sec. IV B)
------------------------------------------------------

[`bdt/z_regression.py`](../s2only_ml/bdt/z_regression.py). Charge-up of
the PTFE walls bends the drift field, so the reconstructed radius depends
on z and the field distortion correction (FDC) needs a depth.

* **Model**: LightGBM regression of -sqrt(-z) (the diffusion scaling) from
  `(s2_area [PE], w50, w90, t_rise [µs])`. Parameters: `Z_REGRESSION_PARAMS`,
  1000 rounds, 20% of the sample held out for validation.
* **Training sample**: waveform simulation of S2s uniform in the TPC, with
  the simulated volume extended below the cathode (true depth down to
  -248.7 cm) to avoid a boundary effect at the bottom.
* **Target**: the true depth mapped onto the event-level `z`, the
  reconstructed depth after the field distortion correction (equal to
  `z_naive`, the depth from the drift time, in this simulation), with a
  straight line through the median `z` in 199 bins of true depth on
  [-250, 0] cm, keeping -250 < z ≤ 0 cm (`calibrate_true_depth`).
* **Inputs**: computed in float32 from the event fields, as in the
  processing (`regression_inputs`).
* **Use**: `predict_z` clips the prediction to the drift region
  [-148.65, 0] cm. The FDC map of the detector (not included) gives the
  radial shift δr at (x, y, z); `apply_radial_correction` moves the
  position radially by δr, and `in_fiducial_volume` keeps corrected radii
  below 60.15 cm (SR0) or 59.60 cm (SR1, SR2), as in the S1-S2 light dark
  matter search.

The paper (Fig. 11) shows a depth bias of up to -20 cm with a ±1σ band of
about +10 / -35 cm, and negligible wall events after the radius cut.


Cathode BDT (Sec. IV C)
-----------------------

[`bdt/cathode_bdt.py`](../s2only_ml/bdt/cathode_bdt.py). Electrons from the
cathode (z ≈ -148.5 cm) diffuse the longest and give the widest S2s, but
at low S2 area the widths fluctuate and overlap with the signal.

* **Model**: `HistGradientBoostingClassifier` on
  `(s2_area, s2_range_50p_area, s2_range_90p_area, s2_rise_time)`,
  hyperparameters `CATHODE_BDT_PARAMS`.
* **Training sample** (per science run): waveform simulation of
  spatially uniform signal S2s from the drift region (label 1) and of
  horizontally uniform events at the cathode (label 0), O(10⁶) events each.
  Preselection 100 < S2 < 1000 PE (> 120 PE in SR2) and
  -150 < `z_naive` < 0 cm; events with odd `time // 10`; random train/test
  split of each class (`test_size` 0.2, as in the recorded training run;
  seed 42).
* **Weights**: cathode events flat in S2 area (100 bins in 100-1000 PE);
  signal flat in (S2 area, `z_naive`) (30 × 30 bins). A flat S2 spectrum
  makes the BDT independent of the dark matter model.
* **Threshold**: the ROC point of maximum Asimov significance on the test
  events inside the signal-like width band (100-500 PE in uncorrected S2
  area), weighted flat in `z_naive`.
  The analysis thresholds are 0.3603 / 0.3683 / 0.3879 (SR0 / SR1 / SR2).
  With these weights, in the width band, they keep about 74% / 75% / 65%
  of the simulated signal and reject about 60% of the simulated cathode
  events (released models on the trial samples). The thresholds at 80%
  signal acceptance (`CATHODE_BDT_THRESHOLD_80PCT`; `target_acceptance=0.8`
  takes the ROC point closest to it) bound the cathode sideband. With the
  released SR0 model and the full SR0 simulation, this procedure gives
  0.3620 / 0.3214 with `test_size` 0.2 and 0.3689 / 0.3214 with 0.3; the
  thresholds of the analysis are used as given.
* **Validation** (paper Figs. 14-15): acceptance on ³⁷Ar calibration data
  and wall events (signal-like) and rejection on ²²⁰Rn calibration and
  science-data cathode events, compared with the simulation.

In addition, a veto removes events with a peak below 10 PE 2.15-2.25 ms
before the S2 centre time (about one maximum drift time, part of the
drift-time selection); the paper quotes 14% more cathode events removed
for about 0.5% signal loss. The cathode template takes its width distribution from the
simulation and its cS2 spectrum from the cathode BDT sideband (Eq. 17), see
[`analysis_overview.md`](analysis_overview.md#4-background-model).
