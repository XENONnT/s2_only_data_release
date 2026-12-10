"""Machine-learning methods of the XENONnT S2-only (ionization-only) analysis.

Subpackages are imported on demand so that each model only needs its own
dependencies:

* :mod:`s2only_ml.de_cnf` -- delayed-electron conditional normalizing flow (PyTorch, nflows)
* :mod:`s2only_ml.s2_pattern` -- S2 top-array pattern model (TensorFlow / Keras 3)
* :mod:`s2only_ml.bdt` -- DE BDT, cathode BDT and depth regression (scikit-learn and LightGBM for training)
* :mod:`s2only_ml.background` -- sideband normalisation of the background model (NumPy)
"""

__version__ = "0.1.0"

from . import constants  # noqa: F401
