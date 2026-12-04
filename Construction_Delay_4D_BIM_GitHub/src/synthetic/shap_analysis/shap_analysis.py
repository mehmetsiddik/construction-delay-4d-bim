"""
shap_analysis.py
================
Out-of-sample SHAP analysis of the primary model (GBRT).

* SHAP values are computed with the exact TreeSHAP implementation in
  models/treeshap.py (verified against brute-force Shapley values).
* Every task is explained by the outer-fold model that did NOT see it
  during training (5-fold, repeat 0 of the benchmark).
* There is no "simulation mode": if a model cannot be explained exactly,
  the script stops.

Because the data are synthetic, the true driver set of every target is
known (common.true_driver_sets). We therefore test explanation fidelity:
does SHAP recover the relationships that generated the data?
"""
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "models"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

from common import FIG_P, LABELS, MDL_P, TARGETS, load, save_results, true_driver_sets
from treeshap import self_test, shap_values

SHORT = {"risk_score_": "RS_", "_availability": "_avail", "rainfall_mm": "rainfall",
         "task_float_days": "task_float", "planned_duration_days": "planned_dur",
         "temp_deviation_c": "temp_dev"}


def short(n):
    for a, b in SHORT.items():
        n = n.replace(a, b)
    return n


def oof_shap(X, fold_models):
    sv = np.zeros(X.shape)
    base = np.zeros(len(X))
    for te, pipe in fold_models:
        Xs = pipe.named_steps["scale"].transform(X.iloc[te])
        v, ev = shap_values(pipe.named_steps["m"], Xs)
        check = np.abs(v.sum(1) + ev - pipe.predict(X.iloc[te])).max()
        assert check < 1e-6, f"additivity violated ({check})"
        sv[te] = v
        base[te] = ev
    return sv, base


def beeswarm(sv, X, lab, top=12):
    imp = np.abs(sv).mean(0)
    idx = np.argsort(imp)[::-1][:top]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for r, j in enumerate(idx[::-1]):
        fv = X.iloc[:, j].values
        fv = (fv - fv.min()) / (np.ptp(fv) + 1e-12)
        yj = r + np.random.default_rng(j).uniform(-.28, .28, len(fv))
        sc = ax.scatter(sv[:, j], yj, c=fv, cmap="coolwarm", s=8, vmin=0, vmax=1, rasterized=True)
    ax.axvline(0, c="k", lw=.7)
    ax.set_yticks(range(top)); ax.set_yticklabels([short(X.columns[j]) for j in idx[::-1]], fontsize=8)
    ax.set_xlabel("SHAP value (days)")
    ax.set_title(f"{lab} delay: out-of-fold SHAP values", fontweight="bold")
    cb = plt.colorbar(sc, ax=ax, fraction=.03, pad=.01); cb.set_label("feature value (low→high)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG_P / f"fig_shap_beeswarm_{lab.lower()}.png", dpi=200); plt.close()


def waterfall(sv, base, pred, X, lab, top=8):
    i = int(np.argmax(pred))
    order = np.argsort(np.abs(sv[i]))[::-1]
    shown, rest = order[:top], order[top:]
    names = [f"{short(X.columns[j])} = {X.iloc[i, j]:.2f}" for j in shown] + [f"{len(rest)} other features"]
    vals = list(sv[i, shown]) + [sv[i, rest].sum()]
    fig, ax = plt.subplots(figsize=(8, 5))
    cum = base[i]
    for r, (nm, v) in enumerate(zip(names, vals)):
        ax.barh(r, v, left=cum, color="#C00000" if v > 0 else "#2E75B6")
        ax.text(cum + v, r, f" {v:+.2f}", va="center", fontsize=8)
        cum += v
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.axvline(base[i], c="grey", ls="--", lw=.8)
    ax.set_xlabel("Predicted delay (days)")
    ax.set_title(f"{lab}: task with highest predicted delay\nbase value {base[i]:.2f} d → prediction {pred[i]:.2f} d",
                 fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG_P / f"fig_shap_waterfall_{lab.lower()}.png", dpi=200); plt.close()
    return {"task_index": i, "base": float(base[i]), "prediction": float(pred[i]),
            "top": [{"feature": X.columns[j], "value": float(X.iloc[i, j]), "shap": float(sv[i, j])}
                    for j in shown[:4]], "other_sum": float(sv[i, rest].sum())}


def crossdelay(all_sv, X, top=20):
    M = np.column_stack([np.abs(all_sv[l]).mean(0) for l in LABELS])
    idx = np.argsort(M.max(1))[::-1][:top]
    data = M[idx]
    fig, ax = plt.subplots(figsize=(7, 8.5))
    sns.heatmap(data / data.max(0, keepdims=True), annot=data, fmt=".2f", cmap="YlOrRd",
                xticklabels=LABELS, yticklabels=[short(X.columns[j]) for j in idx], ax=ax,
                annot_kws={"size": 7}, linewidths=.3,
                cbar_kws={"label": "mean |SHAP| (scaled to column maximum)"})
    ax.set_title("Cross-delay SHAP importance (cell text: mean |SHAP| in days)", fontsize=10, fontweight="bold")
    plt.tight_layout(); plt.savefig(FIG_P / "fig_shap_crossdelay_heatmap.png", dpi=200); plt.close()


if __name__ == "__main__":
    assert self_test(verbose=False), "TreeSHAP self-test failed"
    df, X, Y = load()
    fold_models = pickle.load(open(MDL_P / "fold_models_gbrt.pkl", "rb"))
    drivers = true_driver_sets(X.columns)
    out, all_sv = {}, {}
    for tgt, lab in zip(TARGETS, LABELS):
        sv, base = oof_shap(X, fold_models[lab])
        all_sv[lab] = sv
        np.save(MDL_P / f"shap_{lab.lower()}.npy", sv)
        pred = sv.sum(1) + base
        imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
        mass_true = imp[imp.index.isin(drivers[lab])].sum() / imp.sum()
        top10 = list(imp.index[:10])
        prec10 = np.mean([f in drivers[lab] for f in top10])
        # direction of effect for designed drivers
        signs = {}
        for f in ["rainfall_mm", "task_float_days", "crew_availability", "change_order",
                  "risk_score_weather", "risk_score_labor", "risk_score_material", "risk_score_design"]:
            if f in drivers[lab]:
                j = X.columns.get_loc(f)
                signs[f] = float(spearmanr(X[f], sv[:, j]).correlation)
        out[lab] = {"top10": [{"feature": f, "mean_abs_shap": float(imp[f])} for f in top10],
                    "share_on_true_drivers": float(mass_true), "precision_at_10": float(prec10),
                    "spearman_value_vs_shap": signs,
                    "waterfall": waterfall(sv, base, pred, X, lab)}
        beeswarm(sv, X, lab)
        print(f"  {lab}: share on true drivers={mass_true:.2f}, P@10={prec10:.1f}")
    # features in the top-5 of more than one delay type
    top5 = {l: [d["feature"] for d in out[l]["top10"][:5]] for l in LABELS}
    shared = sorted({f for l in LABELS for f in top5[l] if sum(f in top5[m] for m in LABELS) > 1})
    crossdelay(all_sv, X)
    pd.concat([pd.DataFrame(all_sv[l], columns=X.columns).assign(delay_type=l) for l in LABELS]) \
        .to_csv(MDL_P / "shap_values_all.csv", index=False)
    save_results("shap", {"per_target": out, "shared_top5": shared, "top5": top5})
    print("Shared top-5 drivers:", shared)
