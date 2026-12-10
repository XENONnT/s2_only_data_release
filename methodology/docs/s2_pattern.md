Accidental electrons: the S2 pattern model
==========================================

Paper: Sec. III. Code: [`s2only_ml/s2_pattern`](../s2only_ml/s2_pattern).
Example: [`examples/s2_pattern_training.py`](../examples/s2_pattern_training.py), on the
released Kr-83m or radon calibration sample ([`data/`](../data/README.md)). The
released SR0 and SR1 models load as in the [README](../README.md#using-the-trained-models).

Accidental electrons (AE) are single electrons close in time that are
reconstructed as one S2. If they were extracted at different positions, the
top-array light pattern is not that of a single point source. The model
predicts the top-array pattern of a point-like S2 at (x, y), and a
likelihood compares it with the observed pattern.


Model
-----

[`model.py`](../s2only_ml/s2_pattern/model.py) (Keras 3, paper Fig. 6). For an
S2 at `xy` with observed PE `k` on the 253 top PMTs:

1. Repeat `xy` once per active PMT and compute 12 geometric features per
   PMT: distance and symmetrised angle to the PMT, position rotated to the
   anode-wire direction (the second coordinate is y (sin a + cos a), as in
   the processing code), distance to the nearest anode wire, radius,
   distance to the wall, PMT position, distances to the two transverse
   wires. The exact expressions are in the docstring of
   `PMTGeometryFeatures`.
2. A 1×1 convolution stack (96, 48, 24, 12 ReLU channels, then 1 sigmoid
   channel) shared by all PMTs gives a correction r_i(x).
3. Multiply by a trainable per-PMT weight w_i (layer `i0`) and by the
   simulated pattern m_i^sim(x) (inverse-distance average of the 4 nearest
   grid points of the optical map), and normalise over the active PMTs (Eq. 10):

       λ_i = A · w_i m_i^sim(x) r_i(x) / Σ_j w_j m_j^sim(x) r_j(x)

   with A the summed PE of the active top PMTs.

Inputs are `{"xx": [n, 2] positions in cm, "yy": [n, 253] PE per top PMT}`.
`likelihood_model(net)` returns `(loss term, χ²_pat/N_top)` per event and
`fraction_model(net)` the light fractions of the active PMTs.


Likelihood
----------

Layer `PatternLikelihood`, Eqs. (11)-(13). With
f(k; λ) = k ln λ - ln Γ(k + 1) - λ:

    g(λ_i)       = c_dpe λ_i + (σ_i λ_i^γ_i)² + 0.1
    -2 log L_i   = -2 [ (f(k_i; λ_i) - f(λ_i; λ_i)) λ_i / g_i - ½ log(2π g_i) ]
    χ²_pat/N_top = -(2 / N_top) Σ_i (f(k_i; λ_i) - f(λ_i; λ_i)) λ_i / g_i

σ_i = 0.1 × `sigma` and γ_i = `power` are trainable per PMT. The c_dpe λ
term accounts for double photoelectron emission; for Poisson-distributed
k_i with λ_i ≫ 1 and a small σ_i term, χ²_pat/N_top ≈ 1/c_dpe. The code uses
c_dpe = 1.2 (`PATTERN_DPE_VARIANCE`), as the processing that computed
χ²_pat/N_top for the analysis; the SR0 processing also clipped λ and k at
10⁻³ PE (`pe_floor=1e-3`, stored in the SR0 model file). The processing
computed χ²_pat/N_top only for S2s above 10 PE with some light on the top
array, and set it to NaN otherwise; the model here has no such mask.


Training
--------

[`train.py`](../s2only_ml/s2_pattern/train.py). Training data are
calibration S2s with reconstructed positions and top patterns.
`train_test_split_ordered` keeps the first two thirds for training (in the
order given, not at random). The loss is the model output divided by 10,
so it uses the c_dpe and `pe_floor` of the model. `i0` starts from the 99th
percentile of the simulated map over the training positions. Events with a
missing position or pattern, or reconstructed outside the TPC radius
(66.4 cm, where the model can return NaN), must be removed first.

The stages below and the batch size of 1024 (`DEFAULT_SCHEDULE`, `train`)
are those of the Kr training notebook, which trained on the first 10⁶
events of a Kr calibration sample without further selection and used
c_dpe = 1.2² = 1.44 in the loss (build the model with `dpe_variance=1.44`
to do the same, and evaluate with 1.2).

The SR0 model of the analysis was trained differently, on radon
calibration data: events with -144 < z < -9 cm (from the drift time) and
a width selection, keeping in each S2 area bin the events below the 95th
percentile of χ²_pat/N_top of an earlier Kr-trained model, with
100 PE < S2 < 10⁶ PE and a reconstructed position; c_dpe = 1.2 with the
10⁻³ PE floor in the loss; batch size 256; and eight stages (learning
rate × epochs: 10⁻² × 20, 5 × 10⁻³ × 15, 5 × 10⁻⁴ × 15, 10⁻⁴ × 10,
10⁻³ × 15, 10⁻⁴ × 15, 10⁻⁴ × 10, 10⁻⁵ × 15), with the same rule for what
is trained (likelihood widths from the fourth stage on, PMT weights at
learning rates ≤ 10⁻⁴). The notebook available for it builds
smaller convolutions (60, 30, 15, 15) than the released SR0 model
(96, 48, 24, 12), so its exact configuration is not reproduced here.

| Stage | Learning rate | Epochs | Likelihood widths trained | PMT weights trained |
|---|---|---|---|---|
| 1 | 1 × 10⁻² | 20 | no | no |
| 2 | 5 × 10⁻³ | 15 | no | no |
| 3 | 5 × 10⁻⁴ | 15 | no | no |
| 4 | 1 × 10⁻³ | 10 | yes | no |
| 5 | 5 × 10⁻⁴ | 15 | yes | no |
| 6 | 1 × 10⁻⁴ | 10 | yes | yes |
| 7 | 1 × 10⁻⁴ | 5 | yes | yes |

[`examples/s2_pattern_training.py`](../examples/s2_pattern_training.py)
runs this schedule (seeded) on a released calibration sample with the SR0
PMTs, training on the first two thirds of the S2s of 100 PE to 10⁶ PE
inside the TPC, and evaluates the last third with the SR0 processing
settings (c_dpe = 1.2, PE floor). Median χ²_pat/N_top of those S2s:

| Sample | Training / test S2s | Network trained in the example | Released SR0 model |
|---|---|---|---|
| Kr-83m (`kr`) | 3,827 / 1,913 | 1.59 | 1.14 |
| radon (`radon`) | 25,873 / 12,937 | 0.85 | 1.07 |

On the Kr sample, 4,000 S2s are too few. On the radon sample the new
network describes S2s from the same hour as its training S2s better than
the released model does; it is not tested on other data. The example
shows how the training runs; use the released models for the analysis.

Validation (paper Figs. 7-8): predicted λ against observed k for every
active PMT of the test events, and light response functions of single PMTs
compared with calibration data and simulation.


Selection and background model
------------------------------

An S2 passes the pattern selection
([`selections.py`](../s2only_ml/selections.py), `passes_pattern_cut`) if

    χ²_pat/N_top < -1.2 exp(-S2 / 620 PE) + 1.27      (always passes above 3 × 10⁴ PE)

with S2 the uncorrected area; a NaN χ²_pat/N_top (see above) fails it below
3 × 10⁴ PE. Events failing it with
0.5 < χ²_pat/N_top < 0.8 give the shape of the residual AE background; its
rate comes from a high-width sideband, see
[`analysis_overview.md`](analysis_overview.md#4-background-model).


Model files
-----------

[`io.py`](../s2only_ml/s2_pattern/io.py) writes a model as two NumPy files:

* the optical map, `csys` (grid, cm) and `vmap` (values for the 253 top
  PMTs, NaN for PMTs no model uses); one file serves several models;
* the model: `alive_pmt_mask`, `pmt_positions` of the active PMTs, the
  arrays of `model.get_weights()` as `weight_0 ... weight_12`, and a JSON
  `metadata` entry with the likelihood settings `dpe_variance` (c_dpe) and
  `pe_floor`.

`load_model(model_file, optical_map_file)` rebuilds the network with the
stored settings (keyword arguments override them) and checks every weight
shape. The metadata also holds the architecture (`conv_channels`,
`tpc_radius`, `n_neighbors`).
