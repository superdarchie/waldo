"""Tiny pure-numpy evaluator for gradient-boosted trees exported from scikit-learn's
HistGradientBoostingClassifier (no sklearn needed at chart time), plus the exporter.

A model is a dict {"classes": [...], "baseline": [[...]], "trees": [[tree, ...] per iteration]}
where each tree is (feature, threshold, left, right, value, is_leaf) as parallel lists.
Numeric features only; a sample goes left when x <= threshold (sklearn semantics).
"""
from __future__ import annotations

import numpy as np


def export(model) -> dict:
    trees = []
    for it in model._predictors:
        row = []
        for pred in it:
            nd = pred.nodes
            leaf = [int(x) for x in nd["is_leaf"]]
            row.append(([0 if lf else int(x) for x, lf in zip(nd["feature_idx"], leaf)],
                        [0 if lf else round(float(x), 4) for x, lf in zip(nd["num_threshold"], leaf)],
                        [int(x) for x in nd["left"]], [int(x) for x in nd["right"]],
                        [round(float(x), 5) if lf else 0 for x, lf in zip(nd["value"], leaf)], leaf))
        trees.append(row)
    base = np.asarray(model._baseline_prediction, dtype=float).reshape(-1).tolist()
    return {"classes": [int(c) if float(c).is_integer() else float(c) for c in model.classes_],
            "baseline": base, "trees": trees}


def _tree_eval(tree, X: np.ndarray) -> np.ndarray:
    feat, thr, left, right, value, leaf = (np.asarray(a) for a in tree)
    node = np.zeros(len(X), dtype=np.int64)
    rows = np.arange(len(X))
    for _ in range(64):
        act = leaf[node] == 0
        if not act.any():
            break
        f = feat[node[act]]
        go_left = X[rows[act], f] <= thr[node[act]]
        node[act] = np.where(go_left, left[node[act]], right[node[act]])
    return value[node]


def raw_scores(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    k = len(model["baseline"])
    out = np.tile(np.asarray(model["baseline"], dtype=float), (len(X), 1))
    for it in model["trees"]:
        for j, tree in enumerate(it):
            out[:, j] += _tree_eval(tree, X)
    return out if k > 1 else out[:, 0]


def predict_proba(model: dict, X: np.ndarray) -> np.ndarray:
    """Binary: P(class 1) per row. Multi-class: (n, k) softmax matrix."""
    r = raw_scores(model, X)
    if r.ndim == 1:
        return 1.0 / (1.0 + np.exp(-r))
    r = r - r.max(axis=1, keepdims=True)
    e = np.exp(r)
    return e / e.sum(axis=1, keepdims=True)
