How the S2-only analysis handles instrumental backgrounds
=========================================================

This page gives the analysis chain end to end and points to the code and
to the detailed page of each model.


1. Events and observables
-------------------------

An S2-only event is an S2 without a valid S1 (no S1 above 3 PE). Without
the S1 the depth is not measured, so the analysis relies on the S2 itself:

| Observable | Field | Used by |
|---|---|---|
| S2 area, corrected S2 area (cS2) | `s2_area`, `cs2_wo_elifecorr` | everything; cS2 is the fit observable |
| Waveform widths w50 = t75 - t25, w90 = t95 - t5 | `s2_range_50p_area`, `s2_range_90p_area` | width selection, all BDTs, DE flow |
| Rise time t50 - t10 | `s2_rise_time` | all BDTs, DE flow |
| Position | `s2_x`, `s2_y` | fiducial selection, DE flow, pattern model |
| Top-array PE per PMT (253 channels) | `s2_area_per_channel[:253]` | S2 pattern model |
| Area fraction top | `cs2_area_fraction_top` (event), `area_fraction_top` (peak) | top-region selection; DE flow |
| History: earlier S2s ≥ 10⁴ PE within 1 s | peaks of the same run | CNF score |

The region of interest (ROI) is 100 < S2 < 500 PE and 80 < cS2 < 500 PE
inside a signal-like band in (cS2, w50)
([`selections.py`](../s2only_ml/selections.py)). The templates of the main
release (`../data/templates`) are binned in cS2 with the edges
`ROI_CS2_BINS_PE`.


2. Backgrounds and how each is handled
--------------------------------------

| Background | Origin | Mitigation | Background model (shape / rate) |
|---|---|---|---|
| Delayed electrons (DE) | electrons released after large S2s | CNF score + DE BDT | CNF simulation salted into data / DE sideband |
| Accidental electrons (AE) | pile-up of single electrons | S2 pattern selection | events failing the pattern selection / AE sideband |
| Wall | ²¹⁰Pb plate-out on the PTFE walls | depth regression → field distortion correction → radius cut | negligible after the cut |
| Cathode | radioactivity on the cathode | cathode BDT, S1 veto at the maximum drift time | waveform simulation / cathode BDT sideband |
| Top region | gate, top screening wires, top PMTs, gas | w50 > 4 µs, temporal veto, cS2 AFT band | negligible after the cuts (paper) |


3. Selection chain
------------------

The ML selections come after the ROI and data-quality selections. Among
the latter, the time veto matters most here: it removes events within one
(SR0) or two (SR1, SR2) maximum drift times after a large S1 (> 10³ PE) or S2
(> 10⁴ PE), which removes the prompt photoionisation electrons. The
selections below apply to every event, in any order:

1. **Top region** (Sec. IV A, App. B): w50 > 4 µs; no peak below 10 PE
   1-70 µs before the S2 centre time (gas drift time); cS2 area fraction
   top between a lower and an upper limit that depend on cS2.
2. **Wall** (Sec. IV B): z from the S2 waveform with a BDT regression,
   field distortion correction of (x, y) at that z, corrected radius below
   60.15 cm (SR0) or 59.60 cm (SR1, SR2). → [`boundary_bdts.md`](boundary_bdts.md)
3. **S2 width ROI**: w50 inside the signal-like band.
4. **Cathode** (Sec. IV C): cathode BDT score above 0.3603 / 0.3683 / 0.3879
   (SR0 / SR1 / SR2), keeping about 74% / 75% / 65% of the simulated signal
   in the width band (trial samples); plus a veto on peaks below 10 PE
   2.15-2.25 ms before the S2 centre time (not ML, part of the drift-time
   selection). → [`boundary_bdts.md`](boundary_bdts.md)
5. **AE** (Sec. III): χ²_pat/N_top below
   -1.2 exp(-S2 / 620 PE) + 1.27 (not applied above 3 × 10⁴ PE), about
   97% signal acceptance and 75% AE rejection. → [`s2_pattern.md`](s2_pattern.md)
6. **DE** (Sec. II, App. A): DE BDT score above a threshold per science run
   and run parity (about 90% signal acceptance); events with a NaN input
   are kept. → [`de_cnf.md`](de_cnf.md)


4. Background model
-------------------

Each surviving background gets a cS2 template whose shape comes from a
simulated or control sample and whose rate comes from a sideband of the
science data that the selections above reject. The sideband and shape
samples pass every selection except the S2 width ROI, DE BDT and cathode
BDT, including at most one competing S2 (SR2: counted before the main S2);
the cathode samples also skip the S2 area and cS2 ROI, and the simulated
and S1-tagged cathode samples also the drift-time, S1-area and
pre-S2-junk selections. Simulated samples (signal, CNF DEs, cathode) enter
with even `time // 10` only, the events the BDTs were not trained on.
Code: [`background/sideband.py`](../s2only_ml/background/sideband.py).

**Delayed electrons** (Eqs. 7-9). The CNF simulates DEs after every large
S2 of the science data; they are salted into the reconstructed peaks of the
runs and the events are rebuilt ([`de_cnf.md`](de_cnf.md#de-simulation)).
Sideband: 200 < cS2 < 500 PE, 23.5 < w50 < 40 µs, outside the width ROI,
failing the DE BDT. Each salted DE passing the selection gets the weight

    w_DE = N_data^SB / N_CNF^SB,   relative uncertainty 1 / sqrt(N_data^SB)

(`de_sideband`, `de_normalization`), with 1.14 events in place of an empty
sideband for the uncertainty.

**Accidental electrons** (Eqs. 15-16). Shape: events with cS2 < 6.5 SE
failing the S2 pattern selection with 0.5 < χ²_pat/N_top < 0.8.
Sideband: 80 PE < cS2 < 4.5 SE, 20 < w50 < 45 µs, outside the width ROI.
Each shape event gets the weight

    w_AE = (N_data^SB - N_DE^SB) / N_shape^SB

where N_DE^SB is the weighted DE template in the same sideband
(`ae_shape_region`, `ae_sideband`, `ae_normalization`). The single-electron
gains are in `SE_GAIN_PE`; both SE bounds include half an SE of margin.

**Cathode** (Eq. 17). The width dimensions come from the waveform
simulation of cathode events, the cS2 spectrum from the data. Sideband:
cathode BDT score below its 80%-acceptance threshold, cS2 < 1000 PE,
w50 > 4 µs, w90 < 30 µs. In each cS2 bin (the ROI bins plus seven equal
bins from 500 to 1000 PE):

    N_cath = (N_obs^SB - N_DE^SB - N_AE^SB) / f,   f = N_sim^SB / N_sim^all

N_obs^SB counts the data in the sideband (without the S2 area and cS2 ROI
selections). N_DE^SB and N_AE^SB are the weighted DE and AE templates in
the sideband; these templates keep the S2 area and cS2 ROI selections (the
AE one also cS2 < 6.5 SE), so the leakage is subtracted only inside the
ROI. f is the fraction of simulated cathode events in the sideband; its
uncertainty is the difference to the same fraction for S1-tagged cathode
events of the science data (-152.5 < z < -147 cm, 0 < S1 < 50 PE).

All simulated cathode events are weighted to N_cath per bin (the toy median
below, at least 0.1 per bin, `CATHODE_MIN_BIN_COUNT`). The final template
is the simulated cathode events passing every selection except the
drift-time (which holds the 2.15-2.25 ms veto), S1-area and pre-S2-junk
selections. The uncertainties are propagated with 10⁵ toys (seed 42):
Poisson fluctuations of the observed sideband counts and of the DE and AE
leakage, Gaussian uncertainties on the DE and AE leakage, and a Gaussian
uncertainty on f; negative counts are set to 0. The ±1σ, ±2σ and ±3σ toy
bands are stored as templates rescaled to the total of the median, i.e. as
shape variations (`cathode_sideband`, `cathode_counts_toy_mc`,
`events_weights_from_bins`). Pass the uncertainties the analysis used: the
`sigma_fraction` of `cathode_counts_toy_mc` and the `sigma_de_sideband` of
`ae_normalization` both default to 0.


5. Cross-validation
-------------------

No event is evaluated by a model trained on it:

* **CNF**: trained separately on odd and even runs. Scores and simulation
  for a run use the model trained on the other parity. (The other parity
  served as the test sample that sets the learning-rate schedule.)
* **DE BDT**: trained per run parity on events whose CNF score came from
  the other-parity CNF, and applied to runs of the same parity. Inside the
  sample, events with odd `time // 10` train and the rest test.
* **Cathode BDT, depth regression, S2 pattern model**: trained on
  simulation or calibration data only; the cathode BDT on events with odd
  `time // 10`.


6. What is and is not in this release
-------------------------------------

Included: the four ML models and their training code, the CNF score, the
DE simulation from large S2s, the selections and sideband formulas, and
the numbers they use; the training events of the CNF, Kr-83m and radon
calibration samples for the pattern model, and trial subsets of the
training samples of the BDTs and the depth regression (`data/`).

Not included (detector software): the waveform simulation, salting and
reconstruction of simulated peaks, the data-quality selections (their
definitions are summarised above), the field distortion correction map,
the Geant4 optical simulation that the pattern model starts from (only its
tabulated output, the optical map in `models/`), the SR2 S2 pattern model,
the calibration samples that trained the pattern models, and the statistical inference
(see the main release).
