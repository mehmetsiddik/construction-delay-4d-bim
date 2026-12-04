"""
dynamic_analysis.py
===================
Status-date (in-progress) prediction on DSLIB.

At a status date t_c = q x planned project duration (q = 0.25, 0.50), the
activities that have finished by t_c are observed; the model predicts the
duration ratio of every activity that is still unfinished, and the
predictions are propagated through the baseline network to forecast the
project finish.  Training and testing are grouped by project (5 folds x 3
repeats), and the same status-date construction is applied to training
projects so that features are consistent.

Methods compared for the remaining activities
  * Planned                  : remaining durations as planned
  * Reference class          : training-set mean log ratio
  * Project-to-date ratio    : mean log ratio of this project's finished activities
  * GBRT (static + to-date)  : gradient boosting on ex-ante features plus
                               project-to-date and category-to-date statistics
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "synthetic"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from common import corrected_ttest, holm
from realdata_analysis import DATA, FIG, RES, SEED, load

N_SPLITS, N_REPEATS = 5, 3
QS = [0.25, 0.50]
K_SHRINK = 3.0


def forward(acts, preds, dur, floor, fixed):
    es, ef = {}, {}
    indeg = {a: len(preds[a]) for a in acts}
    succ = {a: [] for a in acts}
    for s in acts:
        for p, _, _ in preds[s]:
            succ[p].append(s)
    q, order = [a for a in acts if indeg[a] == 0], []
    while q:
        a = q.pop(); order.append(a)
        for s in succ[a]:
            indeg[s] -= 1
            if indeg[s] == 0:
                q.append(s)
    for a in order:
        if a in fixed:
            es[a] = fixed[a]
        else:
            lo = floor[a]
            for p, t, l in preds[a]:
                if t == "FS": lo = max(lo, ef[p] + l)
                elif t == "SS": lo = max(lo, es[p] + l)
                elif t == "FF": lo = max(lo, ef[p] + l - dur[a])
                elif t == "SF": lo = max(lo, es[p] + l - dur[a])
            es[a] = lo
        ef[a] = es[a] + dur[a]
    return max(ef.values())


def build(A, F, A_all, q):
    """Return rows (unfinished-at-status modelling activities) with to-date features."""
    A = A.copy()
    A["act_end"] = A.actual_start_off + A.actual_d
    proj_end = A_all.groupby("project").apply(lambda x: (x.base_start_off + x.planned_d).max())
    A["t_c"] = A.project.map(proj_end) * q
    obs = A.act_end <= A.t_c
    rows = []
    for pj, g in A.groupby("project"):
        o = g[obs.loc[g.index]]
        n = len(o)
        pm = o.y.mean() if n else np.nan
        cat_sum = o.groupby("category").y.sum(); cat_n = o.groupby("category").y.size()
        for i in g.index[~obs.loc[g.index]]:
            c = A.at[i, "category"]
            cs, cn = cat_sum.get(c, 0.0), cat_n.get(c, 0)
            rows.append({"idx": i, "todate_n": np.log1p(n), "todate_has": int(n > 0),
                         "todate_mean_y": pm, "todate_late": o.late.mean() if n else np.nan,
                         "todate_cat_y": (cs + K_SHRINK * pm) / (cn + K_SHRINK) if n else np.nan,
                         "started_by_tc": int(A.at[i, "actual_start_off"] <= A.at[i, "t_c"])})
    D = pd.DataFrame(rows).set_index("idx")
    X = pd.concat([F.loc[D.index], D.drop(columns=[])], axis=1)
    return A, obs, X


def run_q(A, F, A_all, R, q):
    A, obs, X = build(A, F, A_all, q)
    idx = X.index.values
    y = A.loc[idx, "y"].values
    grp = A.loc[idx, "project"].values
    out_rows, oof = [], {}
    for r in range(N_REPEATS):
        gkf = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r)
        for k, (tr, te) in enumerate(gkf.split(X, groups=grp)):
            Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
            fill = {c: Xtr[c].mean() for c in ["todate_mean_y", "todate_late", "todate_cat_y"]}
            Xtr = Xtr.fillna(fill); Xte = Xte.fillna(fill)
            preds = {"Planned": np.zeros(len(te)),
                     "Reference class": np.full(len(te), y[tr].mean()),
                     "Project-to-date ratio": Xte.todate_mean_y.values}
            gs = GridSearchCV(GradientBoostingRegressor(n_estimators=200, subsample=0.8, random_state=SEED),
                              {"learning_rate": [0.03, 0.1], "max_depth": [2, 3]}, cv=3).fit(Xtr, y[tr])
            preds["GBRT (static + to-date)"] = gs.predict(Xte)
            sub = A.loc[idx[te]]
            for name, p in preds.items():
                sp = [spearmanr(p[m], y[te][m]).correlation for pj in np.unique(grp[te])
                      for m in [grp[te] == pj] if m.sum() > 5 and np.std(p[m]) > 0 and np.std(y[te][m]) > 0]
                d_pred = (sub.planned_d.values + 1) * np.exp(p) - 1 - sub.planned_d.values
                late = sub.late.values
                out_rows.append({"q": q, "fold": r * N_SPLITS + k, "model": name, "R2": r2_score(y[te], p),
                                 "MAE_log": mean_absolute_error(y[te], p),
                                 "MAE_days": mean_absolute_error(sub.delta.values, d_pred),
                                 "AUC_late": roc_auc_score(late, p) if np.std(p) > 0 else 0.5,
                                 "spearman_within": float(np.nanmean(sp)) if sp else np.nan})
                if r == 0:
                    oof.setdefault(name, pd.Series(np.nan, index=idx)).iloc[te] = p
    S = pd.DataFrame(out_rows)

    # project finish forecasts at the status date
    proj_rows = []
    for pj, g_all in A_all.groupby("project"):
        g = A[A.project == pj]
        if len(g) < 0.9 * len(g_all) or g.actual_start_off.isna().any():
            continue
        file_end = (g_all.base_start_off + g_all.planned_d).max()
        acts = list(g_all.id)
        preds_map = {a: [] for a in acts}
        for p_, s_, t_, l_ in R[R.project == pj][["pred", "succ", "type", "lag_d"]].values:
            if p_ in preds_map and s_ in preds_map:
                preds_map[s_].append((p_, t_, l_))
        floor0 = dict(zip(g_all.id, g_all.base_start_off.fillna(0)))
        base = dict(zip(g_all.id, g_all.planned_d.clip(lower=0)))
        if abs(forward(acts, preds_map, base, floor0, {}) / file_end - 1) > 0.01:
            continue
        t_c = g.t_c.iloc[0]
        actual_end = (g.actual_start_off + g.actual_d).max()
        fixed, dur_known, floor = {}, dict(base), dict(floor0)
        for i, r_ in g.iterrows():
            if r_.actual_start_off <= t_c:                  # started by status date: start known
                fixed[r_.id] = r_.actual_start_off
            else:
                floor[r_.id] = max(floor[r_.id], t_c)
            if obs.loc[i]:
                dur_known[r_.id] = r_.actual_d
        res = {"project": pj, "q": q, "planned_end": file_end, "actual_end": actual_end}
        for name in list(oof) + ["Oracle"]:
            d = dict(dur_known)
            for i in g.index[~obs.loc[g.index]]:
                a = A.at[i, "id"]
                if name == "Oracle":
                    d[a] = A.at[i, "actual_d"]
                else:
                    p = oof[name].get(i, np.nan)
                    p = 0.0 if not np.isfinite(p) else p
                    d[a] = max((A.at[i, "planned_d"] + 1) * np.exp(p) - 1, 0)
            res[name] = forward(acts, preds_map, d, floor, fixed)
        proj_rows.append(res)
    Pq = pd.DataFrame(proj_rows)
    return S, Pq, int(len(X)), int(obs.sum())


if __name__ == "__main__":
    A, F = load()
    A_all = pd.read_csv(DATA / "dslib_activities.csv")
    R = pd.read_csv(DATA / "dslib_relations.csv")
    allS, allP, out = [], [], {}
    for q in QS:
        print(f"status date q={q} ...", flush=True)
        S, Pq, n_rem, n_obs = run_q(A, F, A_all, R, q)
        allS.append(S); allP.append(Pq)
        summ = {m: {k: {"mean": float(g[k].mean()), "sd": float(g[k].std(ddof=1))}
                    for k in ("R2", "MAE_log", "MAE_days", "AUC_late", "spearman_within")}
                for m, g in S.groupby("model")}
        # tests: GBRT vs others on R2 and MAE_log (fold-paired, corrected)
        ref = S[S.model == "GBRT (static + to-date)"].sort_values("fold")
        tests = []
        for m in S.model.unique():
            if m.startswith("GBRT"):
                continue
            o = S[S.model == m].sort_values("fold")
            d1, _, p1 = corrected_ttest(o.MAE_log.values, ref.MAE_log.values, 0.8, 0.2)
            tests.append({"vs": m, "dMAE_log": d1, "p": p1})
        adj = holm([t["p"] for t in tests])
        for t, a in zip(tests, adj):
            t["p_holm"] = float(a)
        err = {}
        methods = [c for c in Pq.columns if c not in ("project", "q", "planned_end", "actual_end")]
        for c in methods:
            err[c] = float(((Pq[c] - Pq.actual_end).abs() / Pq.planned_end).mean())
        wil = {}
        for c in methods:
            if c in ("GBRT (static + to-date)", "Oracle"):
                continue
            a = ((Pq[c] - Pq.actual_end).abs() / Pq.planned_end).values
            b = ((Pq["GBRT (static + to-date)"] - Pq.actual_end).abs() / Pq.planned_end).values
            wil[c] = {"diff": float(np.mean(a - b)), "p": float(wilcoxon(a, b).pvalue)}
        out[str(q)] = {"activity": summ, "tests_MAE_log": tests, "n_projects_forecast": int(len(Pq)),
                       "project_MAE_rel": err, "wilcoxon_vs_GBRT": wil,
                       "remaining_rows": n_rem, "observed_rows": n_obs}
        print(json.dumps(out[str(q)]["project_MAE_rel"], indent=1))
    pd.concat(allS).to_csv(RES / "dynamic_cv_scores.csv", index=False)
    pd.concat(allP).to_csv(RES / "dynamic_project_forecasts.csv", index=False)
    (RES / "dynamic_results.json").write_text(json.dumps(out, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, Pq, q in zip(axes, allP, QS):
        methods = ["Planned", "Reference class", "Project-to-date ratio", "GBRT (static + to-date)", "Oracle"]
        data = [((Pq[m] - Pq.actual_end).abs() / Pq.planned_end * 100).values for m in methods]
        ax.boxplot(data, patch_artist=True, boxprops={"facecolor": "#BFD3EA"}, medianprops={"color": "k"}, showfliers=False)
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Planned", "Ref.\nclass", "Project-\nto-date", "GBRT", "Oracle"], fontsize=8)
        ax.set_title(f"Status date at {int(q*100)}% of planned duration (n={len(Pq)})", fontweight="bold", fontsize=10)
        ax.grid(axis="y", alpha=.3); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("|forecast − actual finish| (% of planned duration)")
    plt.tight_layout(); plt.savefig(FIG / "fig_real_dynamic.png", dpi=200); plt.close()
