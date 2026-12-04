"""
treeshap.py
===========
Exact path-dependent TreeSHAP (Lundberg, Erion & Lee, 2018, Algorithm 2)
for scikit-learn regression trees, gradient-boosted regression trees
(GradientBoostingRegressor) and random forests (RandomForestRegressor).

Pure NumPy/Python implementation with no dependency on the `shap` package,
so the analysis is fully reproducible with scikit-learn alone. Correctness is
verified in `self_test()` against (i) local accuracy (additivity) and
(ii) brute-force Shapley values computed by explicit subset enumeration.
"""

from itertools import combinations
from math import factorial

import numpy as np


# ── core algorithm on a single sklearn `tree_` object ────────────────────────
def _extend(path, pz, po, pi):
    l = len(path)
    path = [list(e) for e in path]          # each e = [d, z, o, w]
    path.append([pi, pz, po, 1.0 if l == 0 else 0.0])
    for i in range(l - 1, -1, -1):
        path[i + 1][3] += po * path[i][3] * (i + 1) / (l + 1)
        path[i][3] = pz * path[i][3] * (l - i) / (l + 1)
    return path


def _unwind(path, i):
    path = [list(e) for e in path]
    l = len(path) - 1
    n = path[l][3]
    zi, oi = path[i][1], path[i][2]
    for j in range(l - 1, -1, -1):
        if oi != 0:
            t = path[j][3]
            path[j][3] = n * (l + 1) / ((j + 1) * oi)
            n = t - path[j][3] * zi * (l - j) / (l + 1)
        else:
            path[j][3] = path[j][3] * (l + 1) / (zi * (l - j))
    for j in range(i, l):
        path[j][0], path[j][1], path[j][2] = path[j + 1][0], path[j + 1][1], path[j + 1][2]
    path.pop()
    return path


def _unwound_sum(path, i):
    return sum(e[3] for e in _unwind(path, i))


def tree_shap(tree, x, n_features):
    """SHAP values of one sklearn tree_ for one sample x (1-D array)."""
    left, right = tree.children_left, tree.children_right
    feat, thr = tree.feature, tree.threshold
    val = tree.value.reshape(tree.value.shape[0], -1)[:, 0]
    cover = tree.weighted_n_node_samples
    phi = np.zeros(n_features)

    def recurse(j, path, pz, po, pi):
        path = _extend(path, pz, po, pi)
        if left[j] == -1:                                  # leaf
            for i in range(1, len(path)):
                w = _unwound_sum(path, i)
                phi[path[i][0]] += w * (path[i][2] - path[i][1]) * val[j]
            return
        d = feat[j]
        hot, cold = (left[j], right[j]) if x[d] <= thr[j] else (right[j], left[j])
        iz = io = 1.0
        k = next((idx for idx in range(1, len(path)) if path[idx][0] == d), None)
        if k is not None:
            iz, io = path[k][1], path[k][2]
            path = _unwind(path, k)
        recurse(hot, path, iz * cover[hot] / cover[j], io, d)
        recurse(cold, path, iz * cover[cold] / cover[j], 0.0, d)

    recurse(0, [], 1.0, 1.0, -1)
    return phi


def tree_expected_value(tree):
    val = tree.value.reshape(tree.value.shape[0], -1)[:, 0]
    return float(val[0])


# ── ensemble wrappers ────────────────────────────────────────────────────────
def _ensemble_trees(model):
    """Return (list_of_tree_objects, per-tree scale, constant offset)."""
    name = type(model).__name__
    if name == "GradientBoostingRegressor":
        trees = [est[0].tree_ for est in model.estimators_]
        scale = model.learning_rate
        init = model.init_
        if init == "zero":
            offset = 0.0
        else:
            offset = float(np.ravel(init.predict(np.zeros((1, model.n_features_in_))))[0])
        return trees, scale, offset
    if name in ("RandomForestRegressor", "ExtraTreesRegressor"):
        trees = [e.tree_ for e in model.estimators_]
        return trees, 1.0 / len(trees), 0.0
    if name == "DecisionTreeRegressor":
        return [model.tree_], 1.0, 0.0
    raise TypeError(f"Unsupported model type: {name}")


def shap_values(model, X):
    """Exact SHAP values (n_samples × n_features) and expected value."""
    # sklearn compares float32-cast inputs with float64 thresholds; replicate exactly
    X = np.asarray(X, dtype=np.float32).astype(np.float64)
    trees, scale, offset = _ensemble_trees(model)
    n, p = X.shape
    out = np.zeros((n, p))
    for t in trees:
        for r in range(n):
            out[r] += tree_shap(t, X[r], p)
    out *= scale
    expected = offset + scale * sum(tree_expected_value(t) for t in trees)
    return out, expected


# ── verification ─────────────────────────────────────────────────────────────
def _cond_expectation(tree, x, S):
    """Path-dependent E[f(x) | x_S] for one tree (Lundberg Alg. 1)."""
    left, right = tree.children_left, tree.children_right
    feat, thr = tree.feature, tree.threshold
    val = tree.value.reshape(tree.value.shape[0], -1)[:, 0]
    cover = tree.weighted_n_node_samples

    def g(j):
        if left[j] == -1:
            return val[j]
        d = feat[j]
        if d in S:
            return g(left[j]) if x[d] <= thr[j] else g(right[j])
        return (g(left[j]) * cover[left[j]] + g(right[j]) * cover[right[j]]) / cover[j]
    return g(0)


def brute_force_shap(model, x):
    trees, scale, offset = _ensemble_trees(model)
    p = len(x)
    phi = np.zeros(p)
    feats = list(range(p))
    for i in feats:
        others = [f for f in feats if f != i]
        for k in range(len(others) + 1):
            wk = factorial(k) * factorial(p - k - 1) / factorial(p)
            for S in combinations(others, k):
                S = set(S)
                f_with = sum(_cond_expectation(t, x, S | {i}) for t in trees)
                f_wo = sum(_cond_expectation(t, x, S) for t in trees)
                phi[i] += wk * (f_with - f_wo)
    return phi * scale


def self_test(verbose=True):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = X[:, 0] * 2 + np.sin(X[:, 1]) + X[:, 2] * X[:, 3] + rng.normal(0, .1, 200)
    ok = True
    for m in (GradientBoostingRegressor(n_estimators=20, max_depth=3, subsample=0.8, random_state=0),
              RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0)):
        m.fit(X, y)
        sv, ev = shap_values(m, X[:20])
        add_err = np.abs(sv.sum(1) + ev - m.predict(X[:20])).max()
        bf_err = max(np.abs(brute_force_shap(m, X[i]) - sv[i]).max() for i in range(3))
        ok &= add_err < 1e-8 and bf_err < 1e-8
        if verbose:
            print(f"  {type(m).__name__}: additivity err={add_err:.2e}, brute-force err={bf_err:.2e}")
    return ok


if __name__ == "__main__":
    print("TreeSHAP self-test:", "PASSED" if self_test() else "FAILED")
