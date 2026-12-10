"""Save and load the BDT classifiers as plain arrays.

A fitted scikit-learn ``HistGradientBoostingClassifier`` (two classes,
numerical features) is stored as its trees: for each node the split feature,
the threshold, the side taken by missing values, the children and the leaf
value. The ``.npz`` file loads with NumPy alone, needs no unpickling, and
:class:`TreeEnsemble` gives the probabilities of the classifier it came
from, whatever the scikit-learn version.
"""

import json

import numpy as np
from scipy.special import expit

from ..npz import npz_path

_ARRAYS = ("feature", "threshold", "missing_left", "left", "right", "is_leaf", "value", "roots")


class TreeEnsemble:
    """Sum of regression trees + baseline; ``predict_proba`` as in scikit-learn.

    Node arrays run over all trees; ``left`` and ``right`` index into them and
    ``roots`` holds the first node of each tree, in boosting order. At a node,
    a value ``<= threshold`` goes left, a missing (NaN) value goes left if
    ``missing_left``.
    """

    def __init__(self, feature, threshold, missing_left, left, right, is_leaf, value, roots, baseline, n_features):
        self.feature = np.asarray(feature, dtype=np.int64)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.missing_left = np.asarray(missing_left, dtype=bool)
        self.left = np.asarray(left, dtype=np.int64)
        self.right = np.asarray(right, dtype=np.int64)
        self.is_leaf = np.asarray(is_leaf, dtype=bool)
        self.value = np.asarray(value, dtype=np.float64)
        self.roots = np.asarray(roots, dtype=np.int64)
        self.baseline = float(baseline)
        self.n_features = int(n_features)

    @property
    def n_trees(self):
        return len(self.roots)

    def decision_function(self, x, chunk_size=None):
        """Raw score (log-odds of class 1) of each row of ``x`` [n, n_features]."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError(f"expected an array of shape (n, {self.n_features}), got {x.shape}")
        chunk_size = chunk_size or max(1, 2_000_000 // max(self.n_trees, 1))
        out = np.empty(len(x))
        for start in range(0, len(x), chunk_size):
            out[start:start + chunk_size] = self._raw(x[start:start + chunk_size])
        return out

    def _raw(self, x):
        rows = np.arange(len(x))[:, None]
        node = np.repeat(self.roots[None, :], len(x), axis=0)
        for _ in range(len(self.value)):  # at most one step per node
            leaf = self.is_leaf[node]
            if leaf.all():
                break
            v = x[rows, self.feature[node]]
            go_left = np.where(np.isnan(v), self.missing_left[node], v <= self.threshold[node])
            node = np.where(leaf, node, np.where(go_left, self.left[node], self.right[node]))
        # Add the trees one by one, in boosting order, as scikit-learn does.
        leaf_value = self.value[node]
        raw = np.full(len(x), self.baseline)
        for t in range(self.n_trees):
            raw += leaf_value[:, t]
        return raw

    def predict_proba(self, x):
        """``[P(class 0), P(class 1)]`` for each row of ``x``."""
        p1 = expit(self.decision_function(x))
        return np.stack([1 - p1, p1], axis=1)


def trees_from_sklearn(classifier):
    """:class:`TreeEnsemble` of a fitted two-class ``HistGradientBoostingClassifier``."""
    if list(classifier.classes_) != [0, 1] or classifier.n_trees_per_iteration_ != 1:
        raise ValueError(f"expected classes [0, 1], got {list(classifier.classes_)}")
    if getattr(classifier, "_preprocessor", None) is not None:
        raise ValueError("categorical features are not supported")
    parts, offset, roots = [], 0, []
    for (predictor,) in classifier._predictors:
        nodes = predictor.nodes
        if nodes["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        parts.append((nodes, offset))
        roots.append(offset)
        offset += len(nodes)
    nodes = np.concatenate([n for n, _ in parts])
    shift = np.concatenate([np.full(len(n), o) for n, o in parts])
    is_leaf = nodes["is_leaf"].astype(bool)
    return TreeEnsemble(
        feature=np.where(is_leaf, 0, nodes["feature_idx"]),
        threshold=np.where(is_leaf, 0.0, nodes["num_threshold"]),
        missing_left=nodes["missing_go_to_left"].astype(bool) & ~is_leaf,
        left=np.where(is_leaf, -1, nodes["left"].astype(np.int64) + shift),
        right=np.where(is_leaf, -1, nodes["right"].astype(np.int64) + shift),
        is_leaf=is_leaf,
        value=np.where(is_leaf, nodes["value"], 0.0),
        roots=roots,
        baseline=np.ravel(classifier._baseline_prediction)[0],
        n_features=classifier.n_features_in_,
    )


def save_classifier(path, classifier, features, threshold=None, **metadata):
    """Write ``classifier`` (fitted scikit-learn model or :class:`TreeEnsemble`) to an ``.npz`` file.

    ``features`` (input order), ``threshold`` and ``metadata`` are stored in
    the file as JSON. ``path`` may also be an open binary file; ``.npz`` is
    appended to a file name without it.
    """
    if not isinstance(classifier, TreeEnsemble):
        import sklearn

        metadata.setdefault("sklearn_version", sklearn.__version__)
        classifier = trees_from_sklearn(classifier)
    if len(features) != classifier.n_features:
        raise ValueError(f"{len(features)} features given, the model has {classifier.n_features}")
    meta = {"features": list(features), "threshold": threshold, "n_trees": classifier.n_trees, **metadata}
    np.savez_compressed(
        npz_path(path),
        **{k: getattr(classifier, k) for k in _ARRAYS},
        baseline=np.float64(classifier.baseline),
        metadata=np.array(json.dumps(meta)),
    )


def load_classifier(path):
    """Return ``(TreeEnsemble, metadata)`` from a file written by :func:`save_classifier`."""
    with np.load(npz_path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        model = TreeEnsemble(
            **{k: data[k] for k in _ARRAYS},
            baseline=data["baseline"],
            n_features=len(meta["features"]),
        )
    return model, meta
