"""
ml_pipeline.py
==============
Model benchmarking for task-level delay prediction (revised, leakage-free).

Protocol
--------
* Outer loop : RepeatedKFold (5 folds x 3 repeats = 15 paired folds)
* Inner loop : 3-fold GridSearchCV for hyper-parameters of every model
* Scaling    : MinMaxScaler fitted inside each training fold (Pipeline)
* Metrics    : R2, RMSE, MAE per fold (MAPE is not used: 23-44 % of targets are 0)
* Tests      : Nadeau-Bengio corrected resampled t-test, Holm adjustment

Also evaluates
* Stacking / Blending / Voting with an identical base-learner set
* Native multi-output Random Forest vs four independent Random Forests
* 90 % prediction intervals from inner cross-validated residuals
* Out-of-fold (OOF) predictions for every task (repeat 0) -> used by the BIM layer
"""
import copy
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestRegressor,
                              StackingRegressor, VotingRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR, LinearSVR
from sklearn.tree import DecisionTreeRegressor

from common import (FIG_P, LABELS, MDL_P, SEED, TARGETS, corrected_ttest, holm,
                    load, save_results)

N_SPLITS, N_REPEATS = 5, 3
ALPHA = 0.10                         # 90 % prediction intervals


def pipe(est):
    return Pipeline([("scale", MinMaxScaler()), ("m", est)])


MODELS = {
    "RBF-SVR": (pipe(SVR(kernel="rbf")),
                {"m__C": [1, 10, 100], "m__gamma": ["scale", 0.01]}),
    "Linear SVR": (pipe(LinearSVR(max_iter=50000, random_state=SEED)),
                   {"m__C": [0.1, 1, 10]}),
    "MLP": (pipe(MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                              solver="adam", max_iter=2000, early_stopping=True,
                              random_state=SEED)),
            {"m__alpha": [1e-4, 1e-2, 1e-1]}),
    "DT": (pipe(DecisionTreeRegressor(random_state=SEED)),
           {"m__max_depth": [3, 5, 8], "m__min_samples_leaf": [5, 10]}),
    "RF": (pipe(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1)),
           {"m__max_features": [0.33, 1.0], "m__min_samples_leaf": [1, 5]}),
    "GBRT": (pipe(GradientBoostingRegressor(n_estimators=200, subsample=0.8,
                                            random_state=SEED)),
             {"m__learning_rate": [0.03, 0.1], "m__max_depth": [2, 3]}),
}
PRIMARY = "GBRT"


def metrics(y, p):
    return {"R2": r2_score(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": mean_absolute_error(y, p)}


def interval_halfwidth(est, X_tr, y_tr):
    """Half-width from inner 5-fold CV residuals (CV-residual conformal interval)."""
    res = np.abs(y_tr - cross_val_predict(clone(est), X_tr, y_tr,
                                          cv=KFold(5, shuffle=True, random_state=SEED)))
    n = len(res)
    q = min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)
    return float(np.quantile(res, q, method="higher"))


# ════════════════════════════════════════════════════════════════════════════
def benchmark(X, Y):
    rkf = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    folds = list(rkf.split(X))
    rows, best_params = [], []
    oof = {t: np.full(len(X), np.nan) for t in LABELS}
    oof_hw = {t: np.full(len(X), np.nan) for t in LABELS}
    fold_models = {t: [] for t in LABELS}           # repeat-0 primary models

    for f_idx, (tr, te) in enumerate(folds):
        rep = f_idx // N_SPLITS
        for tgt, lab in zip(TARGETS, LABELS):
            ytr, yte = Y[tgt].values[tr], Y[tgt].values[te]
            for name, (est, grid) in MODELS.items():
                gs = GridSearchCV(clone(est), grid, cv=3, scoring="r2", n_jobs=2)
                gs.fit(X.iloc[tr], ytr)
                pred = gs.predict(X.iloc[te])
                rows.append({"fold": f_idx, "repeat": rep, "target": lab, "model": name,
                             **metrics(yte, pred)})
                best_params.append({"fold": f_idx, "target": lab, "model": name,
                                    **{k.replace("m__", ""): v for k, v in gs.best_params_.items()}})
                if rep == 0 and name == PRIMARY:
                    oof[lab][te] = pred
                    oof_hw[lab][te] = interval_halfwidth(gs.best_estimator_, X.iloc[tr], ytr)
                    fold_models[lab].append((te, gs.best_estimator_))
        print(f"  outer fold {f_idx + 1}/{len(folds)} done", flush=True)
    return folds, pd.DataFrame(rows), pd.DataFrame(best_params), oof, oof_hw, fold_models


# ════════════════════════════════════════════════════════════════════════════
BASES = lambda: [
    ("rf", pipe(RandomForestRegressor(n_estimators=300, max_features=0.33,
                                      random_state=SEED, n_jobs=1))),
    ("gbrt", pipe(GradientBoostingRegressor(n_estimators=200, learning_rate=0.03,
                                            max_depth=2, subsample=0.8, random_state=SEED))),
    ("svr", pipe(SVR(kernel="rbf", C=10))),
    ("mlp", pipe(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=2000,
                              early_stopping=True, random_state=SEED))),
]


def blending_predict(X_tr, y_tr, X_te):
    Xa, Xb, ya, yb = train_test_split(X_tr, y_tr, test_size=0.25, random_state=SEED)
    bases = [clone(b) for _, b in BASES()]
    for b in bases:
        b.fit(Xa, ya)
    meta = LinearRegression(positive=True).fit(np.column_stack([b.predict(Xb) for b in bases]), yb)
    return meta.predict(np.column_stack([b.predict(X_te) for b in bases]))


def ensembles_and_joint(X, Y, folds):
    rows = []
    for f_idx, (tr, te) in enumerate(folds):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        for tgt, lab in zip(TARGETS, LABELS):
            ytr, yte = Y[tgt].values[tr], Y[tgt].values[te]
            stack = StackingRegressor(BASES(), final_estimator=LinearRegression(positive=True),
                                      cv=5, n_jobs=1).fit(Xtr, ytr)
            vote = VotingRegressor(BASES(), n_jobs=1).fit(Xtr, ytr)
            for name, pred in (("Stacking", stack.predict(Xte)),
                               ("Blending", blending_predict(Xtr, ytr, Xte)),
                               ("Voting", vote.predict(Xte))):
                rows.append({"fold": f_idx, "target": lab, "model": name, **metrics(yte, pred)})
        # joint (native multi-output) vs independent Random Forests, identical settings
        rf_kw = dict(n_estimators=300, max_features=0.33, random_state=SEED, n_jobs=2)
        joint = RandomForestRegressor(**rf_kw).fit(Xtr, Y.values[tr]).predict(Xte)
        for j, (tgt, lab) in enumerate(zip(TARGETS, LABELS)):
            ind = RandomForestRegressor(**rf_kw).fit(Xtr, Y[tgt].values[tr]).predict(Xte)
            rows.append({"fold": f_idx, "target": lab, "model": "RF-joint",
                         **metrics(Y[tgt].values[te], joint[:, j])})
            rows.append({"fold": f_idx, "target": lab, "model": "RF-independent",
                         **metrics(Y[tgt].values[te], ind)})
        print(f"  ensemble/joint fold {f_idx + 1}/{len(folds)} done", flush=True)
    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════════
def summarise(df_scores, n_train, n_test, reference, others):
    summary, tests = {}, {}
    for lab in LABELS:
        d = df_scores[df_scores.target == lab]
        summary[lab] = {m: {k: {"mean": float(g[k].mean()), "sd": float(g[k].std(ddof=1))}
                            for k in ("R2", "RMSE", "MAE")}
                        for m, g in d.groupby("model")}
        ref = d[d.model == reference].sort_values("fold")["R2"].values
        res = []
        for m in others:
            oth = d[d.model == m].sort_values("fold")["R2"].values
            diff, t, p = corrected_ttest(ref, oth, n_train, n_test)
            res.append({"vs": m, "dR2": diff, "t": t, "p": p})
        adj = holm([r["p"] for r in res])
        for r, a in zip(res, adj):
            r["p_holm"] = float(a)
        tests[lab] = res
    return summary, tests


def fig_cv_boxplots(df):
    order = list(MODELS)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for ax, lab in zip(axes, LABELS):
        d = df[df.target == lab]
        data = [d[d.model == m]["R2"].values for m in order]
        bp = ax.boxplot(data, patch_artist=True, medianprops={"color": "black"})
        for patch, m in zip(bp["boxes"], order):
            patch.set_facecolor("#2E75B6" if m == PRIMARY else "#BFD3EA")
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
        ax.set_title(lab, fontweight="bold")
        ax.grid(axis="y", alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test R$^2$ (15 outer folds)")
    plt.tight_layout()
    plt.savefig(FIG_P / "fig_cv_r2_boxplot.png", dpi=200, bbox_inches="tight")
    plt.close()


def fig_ensemble_joint(df_main, df_ens):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    names = [PRIMARY, "Stacking", "Blending", "Voting"]
    cols = ["#2E75B6", "#1F3864", "#ED7D31", "#70AD47"]
    x = np.arange(4)
    w = 0.2
    both = pd.concat([df_main[df_main.model == PRIMARY], df_ens])
    for j, (n, c) in enumerate(zip(names, cols)):
        g = both[both.model == n].groupby("target")["R2"]
        m, s = g.mean().reindex(LABELS), g.std().reindex(LABELS)
        axes[0].bar(x + (j - 1.5) * w, m, w, yerr=s, capsize=2, color=c, label=n)
    axes[0].set_xticks(x); axes[0].set_xticklabels(LABELS)
    axes[0].set_ylabel("Mean test R$^2$ ± SD"); axes[0].set_title("(a) Ensembles vs. GBRT", fontweight="bold")
    axes[0].legend(fontsize=8, ncol=2); axes[0].set_ylim(0, 1)
    for j, (n, c) in enumerate(zip(["RF-independent", "RF-joint"], ["#BFD3EA", "#1F3864"])):
        g = df_ens[df_ens.model == n].groupby("target")["R2"]
        m, s = g.mean().reindex(LABELS), g.std().reindex(LABELS)
        axes[1].bar(x + (j - 0.5) * 0.35, m, 0.35, yerr=s, capsize=2, color=c, label=n)
    axes[1].set_xticks(x); axes[1].set_xticklabels(LABELS)
    axes[1].set_title("(b) Joint vs. independent Random Forests", fontweight="bold")
    axes[1].legend(fontsize=8); axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
    plt.savefig(FIG_P / "fig_ensemble_joint.png", dpi=200, bbox_inches="tight")
    plt.close()


def fig_intervals(Y, oof, hw):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    cov = {}
    for ax, tgt, lab in zip(axes, TARGETS, LABELS):
        y = Y[tgt].values
        p, h = oof[lab], hw[lab]
        inside = (y >= p - h) & (y <= p + h)
        cov[lab] = {"coverage": float(inside.mean()), "mean_width": float((2 * h).mean())}
        ax.errorbar(p, y, xerr=h, fmt="none", ecolor="#BFD3EA", alpha=.5, lw=.8)
        ax.scatter(p[inside], y[inside], s=8, c="#2E75B6", label="inside 90% PI")
        ax.scatter(p[~inside], y[~inside], s=10, c="#C00000", label="outside")
        lim = [min(p.min(), y.min()) - .5, max(p.max(), y.max()) + .5]
        ax.plot(lim, lim, "k--", lw=.8)
        ax.set_title(f"{lab}: coverage {cov[lab]['coverage']:.0%}", fontweight="bold")
        ax.set_xlabel("Out-of-fold prediction (days)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Synthetic target (days)")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG_P / "fig_prediction_intervals.png", dpi=200, bbox_inches="tight")
    plt.close()
    return cov


# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    df, X, Y = load()
    n = len(X)
    n_test = n // N_SPLITS
    n_train = n - n_test
    print(f"Tasks: {n}, features: {X.shape[1]}")

    desc = {"n_tasks": n, "n_features": X.shape[1],
            "target_mean": Y.mean().round(3).set_axis(LABELS).to_dict(),
            "target_sd": Y.std().round(3).set_axis(LABELS).to_dict(),
            "share_zero": (Y == 0).mean().round(3).set_axis(LABELS).to_dict(),
            "pearson": Y.set_axis(LABELS, axis=1).corr().round(3).to_dict()}
    save_results("data", desc)

    print("[1] Nested repeated CV benchmark ...")
    folds, scores, params, oof, oof_hw, fold_models = benchmark(X, Y)
    scores.to_csv(MDL_P / "cv_scores.csv", index=False)
    params.to_csv(MDL_P / "cv_best_params.csv", index=False)
    summ, tests = summarise(scores, n_train, n_test, PRIMARY,
                            [m for m in MODELS if m != PRIMARY])
    save_results("benchmark", {"summary": summ, "tests_vs_GBRT": tests,
                               "protocol": f"{N_SPLITS}-fold x {N_REPEATS} repeats, inner 3-fold grid search"})

    print("[2] Ensembles and joint-vs-independent ...")
    ens = ensembles_and_joint(X, Y, folds)
    ens.to_csv(MDL_P / "cv_scores_ensembles.csv", index=False)
    both = pd.concat([scores[scores.model == PRIMARY], ens])
    s_ens, t_ens = summarise(both, n_train, n_test, PRIMARY, ["Stacking", "Blending", "Voting"])
    s_j, t_j = summarise(ens[ens.model.isin(["RF-joint", "RF-independent"])], n_train, n_test, "RF-joint", ["RF-independent"])
    save_results("ensembles", {"summary": s_ens, "tests_vs_GBRT": t_ens})
    save_results("joint_vs_independent", {"summary": s_j, "tests": t_j})

    print("[3] Intervals, OOF predictions, figures ...")
    cov = fig_intervals(Y, oof, oof_hw)
    save_results("intervals", {"alpha": ALPHA, **cov})
    out = pd.DataFrame({"task_id": df["task_id"]})
    for tgt, lab in zip(TARGETS, LABELS):
        out[f"true_{lab.lower()}"] = Y[tgt].values
        out[f"pred_{lab.lower()}"] = np.clip(oof[lab], 0, None)
        out[f"hw_{lab.lower()}"] = oof_hw[lab]
    out.to_csv(MDL_P / "oof_predictions.csv", index=False)
    with open(MDL_P / "fold_models_gbrt.pkl", "wb") as fh:
        pickle.dump(fold_models, fh)
    fig_cv_boxplots(scores)
    fig_ensemble_joint(scores, ens)
    print("ML pipeline complete.")
