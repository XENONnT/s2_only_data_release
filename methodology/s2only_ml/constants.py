"""Numbers of the XENONnT S2-only analysis used by the machine-learning models.

Units: times and widths in ns, areas in PE, positions in cm, unless stated
otherwise. Equation and section numbers refer to the methodology paper.
"""

# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
TPC_RADIUS_CM = 66.4
TPC_LENGTH_CM = 148.6515
N_TOP_PMTS = 253
MAX_DRIFT_TIME_NS = 2.2e6

# Radial fiducial boundary on the field-distortion-corrected radius (Sec. IV B).
FIDUCIAL_RADIUS_CM = {"sr0": 60.15, "sr1": 59.60, "sr2": 59.60}

# ---------------------------------------------------------------------------
# Delayed electrons: conditional normalizing flow (Sec. II)
# ---------------------------------------------------------------------------
# Condition vector c of Eq. (1), in this order.
CNF_CONDITION_FIELDS = ("area", "x", "y", "pi_rate")

# Isolated-S2 feature vector u of Eq. (2), in this order. "delta_t" is the
# isolated-S2 time minus the large-S2 start time; "pattern_chi2" is
# chi2_pat / N_top of Eq. (13).
CNF_FEATURE_FIELDS = (
    "delta_t",
    "area",
    "x",
    "y",
    "range_50p_area",
    "range_90p_area",
    "rise_time",
    "area_fraction_top",
    "pattern_chi2",
)

# delta_t separating the in-drift and out-of-drift models.
CNF_DRIFT_SPLIT_NS = {"sr0": 2.2e6, "sr1": 4.4e6, "sr2": 4.4e6}
# Minimum hidden units of the rate network: 8 in the SR0 and SR1 models, 32 in the SR2 models.
CNF_RATE_HIDDEN_MIN = {"sr0": 8, "sr1": 8, "sr2": 32}
# Lower bound of w50 in its log transform.
CNF_W50_LOWER_BOUND_NS = 4e3
# Large S2s, look-back window and candidate S2s of the CNF score (Eq. 6).
CNF_LARGE_S2_MIN_AREA_PE = 1e4
CNF_TIME_WINDOW_NS = 1e9
CNF_CANDIDATE_MAX_AREA_PE = 1e3
# Isolated S2s of the training sample must be larger than this.
CNF_TRAINING_MIN_ISOLATED_AREA_PE = 70.0
# Fraction of lowest and highest log-likelihood entries trimmed in the loss.
CNF_TRIM_RATIO = 0.01

# ---------------------------------------------------------------------------
# Accidental electrons: S2 pattern model (Sec. III)
# ---------------------------------------------------------------------------
# g(lambda) = c_dpe * lambda + (sigma_i * lambda**gamma_i)**2 + floor   (Eq. 11)
PATTERN_DPE_VARIANCE = 1.2  # c_dpe
PATTERN_VARIANCE_FLOOR = 0.1
# sigma_i = PATTERN_SIGMA_SCALE * (Keras weight "sigma").
PATTERN_SIGMA_SCALE = 0.1

# Selection: chi2_pat/N_top < PATTERN_CUT_SCALE * exp(-S2 / PATTERN_CUT_SHAPE_PE)
# + PATTERN_CUT_CONSTANT, not applied above PATTERN_CUT_MAX_AREA_PE.
PATTERN_CUT_SCALE = -1.2
PATTERN_CUT_SHAPE_PE = 620.0
PATTERN_CUT_CONSTANT = 1.27
PATTERN_CUT_MAX_AREA_PE = 3e4

# chi2_pat / N_top range of the AE shape sample.
AE_SHAPE_CHI2_RANGE = (0.5, 0.8)

# ---------------------------------------------------------------------------
# Boosted decision trees (Secs. II, IV and Appendix A)
# ---------------------------------------------------------------------------
WAVEFORM_FEATURES = ("s2_area", "s2_range_50p_area", "s2_range_90p_area", "s2_rise_time")

DE_BDT_FEATURES = WAVEFORM_FEATURES + ("s2_cnf_score",)
DE_BDT_TARGET_ACCEPTANCE = 0.9
DE_BDT_PARAMS = dict(
    max_iter=500,
    learning_rate=0.02,
    max_depth=10,
    max_bins=150,
    max_leaf_nodes=50,
    min_samples_leaf=150,
    random_state=7,
    class_weight="balanced",
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
)
# Score thresholds per science run and run parity.
DE_BDT_THRESHOLD = {
    "sr0": {"odd": 0.719, "even": 0.743},
    "sr1": {"odd": 0.942, "even": 0.961},
    "sr2": {"odd": 0.6905, "even": 0.7475},
}

CATHODE_BDT_FEATURES = WAVEFORM_FEATURES
# early_stopping is scikit-learn's default 'auto': on above 10000 training events.
CATHODE_BDT_PARAMS = dict(
    max_iter=200,
    learning_rate=0.05,
    max_depth=3,
    max_bins=100,
    max_leaf_nodes=100,
    min_samples_leaf=100,
    random_state=7,
    class_weight="balanced",
)
# Selection thresholds (maximum Asimov significance in the width band).
CATHODE_BDT_THRESHOLD = {"sr0": 0.3603, "sr1": 0.3683, "sr2": 0.3879}
# Thresholds at 80% signal acceptance in the width band; they bound the cathode sideband.
CATHODE_BDT_THRESHOLD_80PCT = {"sr0": 0.3219, "sr1": 0.3303, "sr2": 0.3103}

# Signal-like S2 width band in (area, w50): A * exp(B * area + C) + D [us],
# lower edge shifted up by 1 us.
S2_WIDTH_BAND_LOWER = (0.69431497, -0.00753705, 1.00121866, 2.63843734)
S2_WIDTH_BAND_LOWER_OFFSET_US = 1.0
S2_WIDTH_BAND_UPPER = (2.42037538e00, -5.36460730e-03, 1.20525460e00, 1.15905624e01)

Z_REGRESSION_FEATURES = WAVEFORM_FEATURES
Z_REGRESSION_PARAMS = dict(
    objective="regression",
    metric="mae",
    boosting_type="gbdt",
    learning_rate=0.05,
    num_leaves=101,
    max_depth=-1,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    verbose=-1,
)
Z_REGRESSION_NUM_BOOST_ROUND = 1000
# Lower edge of the true-depth binning and training selection [cm] (the
# simulation reaches -248.7 cm, below the cathode), and the number of bins.
Z_REGRESSION_TRUTH_MIN_CM = -250.0
Z_CALIBRATION_N_BINS = 199

# ---------------------------------------------------------------------------
# Region of interest (ROI) and S2 width selection
# ---------------------------------------------------------------------------
ROI_S2_AREA_RANGE_PE = (100.0, 500.0)
ROI_CS2_RANGE_PE = (80.0, 500.0)
ROI_MAX_S1_AREA_PE = 3.0
S2_WIDTH_MIN_NS = 4e3  # removes top-region events (Sec. IV A)
# cS2 bin edges of the background templates.
ROI_CS2_BINS_PE = (80.0, 140.0, 200.0, 260.0, 320.0, 380.0, 440.0, 500.0)

# ---------------------------------------------------------------------------
# Normalisation sidebands, all in cS2 (Secs. II-IV)
# ---------------------------------------------------------------------------
DE_SIDEBAND_CS2_RANGE_PE = (200.0, 500.0)
DE_SIDEBAND_W50_RANGE_NS = (23.5e3, 40e3)
# AE sideband 80 PE < cS2 < 4.5 SE; AE shape sample cS2 < 6.5 SE.
AE_SIDEBAND_MIN_CS2_PE = 80.0
AE_SIDEBAND_MAX_N_SE = 4.5
AE_SHAPE_MAX_N_SE = 6.5
AE_SIDEBAND_W50_RANGE_NS = (20e3, 45e3)
# Single-electron gain [PE / electron].
SE_GAIN_PE = {"sr0": 31.15, "sr1": 29.43, "sr2": 27.59}
# Cathode sideband: score < CATHODE_BDT_THRESHOLD_80PCT and these bounds.
CATHODE_SIDEBAND_MAX_CS2_PE = 1e3
CATHODE_SIDEBAND_MIN_W50_NS = 4e3
CATHODE_SIDEBAND_MAX_W90_NS = 30e3
# Floor of the per-bin cathode count before the simulated events are weighted.
CATHODE_MIN_BIN_COUNT = 0.1
# Count used for the relative uncertainty of an empty sideband.
EMPTY_SIDEBAND_COUNT = 1.14
