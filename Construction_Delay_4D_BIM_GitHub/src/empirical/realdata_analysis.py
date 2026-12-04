"""
realdata_analysis.py
====================
Empirical validation on the DSLIB library (115 tracked construction projects).

Prediction target (activity level, known only after execution):
    y = log((actual_d + 1) / (planned_d + 1))      (working days)
Features: only information available in the baseline schedule (ex ante):
    activity size/cost/resources, WBS position, network position and CPM float,
    the planner's three-point risk profile, a multilingual work-type category
    derived from the activity name, and project-level descriptors.

Protocol: grouped cross-validation by PROJECT (5 folds x 3 repeats), so every
prediction is for a project the model has never seen.  Baselines: planned
durations (no delay), the training-set mean log-ratio (reference class), and
the sector-specific mean log-ratio.

Also: out-of-fold exact TreeSHAP, float-based risk classes evaluated against
actual outcomes, and project-level finish-date forecasts by propagating the
predicted durations through each project's baseline network.
"""
import json
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "synthetic" / "models"))
sys.path.insert(0, str(HERE.parent / "synthetic"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import corrected_ttest, holm
from treeshap import self_test, shap_values

REPO = HERE.parents[1]
DATA = REPO / "data" / "empirical"
FIG = REPO / "figures" / "empirical"
RES = REPO / "results" / "empirical"
FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
SEED = 42
N_SPLITS, N_REPEATS = 5, 3

# ── work-type categories (Dutch / Spanish / English keywords, first match wins) ──
CATEGORIES = [
    ("design_approval", r"ontwerp|studie|study|stabilit|goedkeur|vergunning|review|approv|permit|design|engineer|interface|plan(?!t)|update|diseñ|aprobaci|estudio|licencia|tender|aanbested|offerte"),
    ("procurement", r"lever|suministro|suminsitro|ferreter|aankoop|bestel|deliver|supply|purchase|procure|order|fabric|productie|compra|adquisi|transport"),
    ("site_earthwork", r"grondwerk|excav|uitgrav|funder|zapata|relleno|terreno|compact|beschoei|riol|tierra|nivelac|trazo|replanteo|paal|pile|earth|foundat|sewer|drain|afbraak|demol|eliminac|cimiento|sondering|bemaling|werf|site|sloop|acarreo|cerco|cama de|granular|vegetac|grava|afvoer"),
    ("structure", r"beton|concreto|concrete|wapening|acero|bekist|encofr|kolom|column|balk|viga|beam|vloerplaat|welfsel|staal|steel|structu|ruwbouw|storten|ontkist|muro|wand|metsel|masonry|slab|losa|tijeral|metalic|curado|formwork|rebar|prefab|trap|stair|kelder|koker|perron|brug|bridge|spoor|rail"),
    ("envelope", r"dak|roof|gevel|facade|fachada|buitenschrijn|isolat|window|raam|cubierta|techo|glas|glaz|lichtstraat|dicht|goot|goten|afleider|alu|zinkwerk|cubre"),
    ("services_mep", r"elektr|electr|sanitair|sanitar|ventil|hvac|leiding|kabel|cable|instala|tuber|desag|agua|plumb|interrupt|verwarm|heating|lift|ascensor|pomp|pump|luminar|alumbrado|install|techniek|camera|signal|señal|aansluit|san/cv|gas|riool"),
    ("finishing", r"afwerk|pleister|schilder|pintura|paint|chape|plafond|ceiling|vloer|floor|piso|tegel|tile|tarraj|binnenschrijn|schrijn|keuken|kitchen|latex|finish|opkuis|limpieza|clean|deur|door|puerta|zoccalo|zocalo|enchap|mortero|vered|sardinel|meubil|furnit|tapijt|carpet|maatwerk|behang|bord"),
]
WEATHER_EXPOSED = {"site_earthwork", "structure", "envelope"}


def categorise(name):
    n = str(name).lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, n):
            return cat
    return "other"


def sector_group(s):
    s = str(s).lower()
    for k in ("residential", "civil", "institutional", "commercial", "industrial"):
        if k in s:
            return k
    return "other"


def load():
    A = pd.read_csv(DATA / "dslib_activities.csv")
    P = pd.read_csv(DATA / "dslib_projects.csv")
    A = A[(A.pct.between(0.999, 1.001)) & (A.planned_d > 0) & A.actual_d.notna()].copy()
    A = A.merge(P[["project", "sector", "n_leaf", "share_nonFS", "SP", "planned_PD_cpm"]], on="project")
    A["category"] = A.name.map(categorise)
    A["sector_g"] = A.sector.map(sector_group)
    A["y"] = np.log((A.actual_d + 1) / (A.planned_d + 1))
    A["delta"] = A.actual_d - A.planned_d
    A["late"] = (A.delta > 0.5).astype(int)
    # ex-ante features
    F = pd.DataFrame(index=A.index)
    F["log_planned_d"] = np.log1p(A.planned_d)
    F["log_cost"] = np.log1p(A.total_cost.clip(lower=0))
    F["log_cost_per_day"] = np.log1p(A.total_cost.clip(lower=0) / A.planned_d)
    F["res_cost_share"] = (A.res_cost / A.total_cost.replace(0, np.nan)).fillna(0).clip(0, 1)
    F["n_res"] = A.n_res
    F["log_res_units"] = np.log1p(A.res_units)
    F["wbs_depth"] = A.wbs_depth
    F["log_siblings"] = np.log1p(A.siblings)
    F["n_pred"] = A.n_pred
    F["n_succ"] = A.n_succ
    F["n_nonfs_pred"] = A.n_nonfs_pred
    F["has_lag"] = A.has_lag
    F["log_total_float"] = np.log1p(A.total_float)
    F["critical"] = A.critical
    F["float_to_duration"] = np.log1p(A.total_float / A.planned_d)
    F["rel_pos"] = A.rel_pos.clip(0, 1)
    F["net_depth_rel"] = A.net_depth / A.groupby("project").net_depth.transform("max")
    F["risk_spread"] = ((A.risk_pess - A.risk_opt) / A.risk_ml.replace(0, np.nan)).fillna(0)
    F["risk_skew"] = (((A.risk_pess - A.risk_ml) - (A.risk_ml - A.risk_opt)) / A.risk_ml.replace(0, np.nan)).fillna(0)
    F["risk_none"] = A.risk_desc.astype(str).str.contains("no risk").astype(int)
    F["log_proj_activities"] = np.log1p(A.n_leaf)
    F["log_proj_duration"] = np.log1p(A.planned_PD_cpm)
    F["proj_share_nonFS"] = A.share_nonFS
    F["proj_SP"] = pd.to_numeric(A.SP, errors="coerce").fillna(pd.to_numeric(A.SP, errors="coerce").median())
    for c in [c for c, _ in CATEGORIES] + ["other"]:
        F[f"cat_{c}"] = (A.category == c).astype(int)
    for s in ["residential", "civil", "institutional", "commercial", "industrial"]:
        F[f"sector_{s}"] = (A.sector_g == s).astype(int)
    return A.reset_index(drop=True), F.reset_index(drop=True)


MODELS = {
    "Ridge": Pipeline([("s", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-2, 3, 12)))]),
    "RF": GridSearchCV(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=2),
                       {"min_samples_leaf": [5, 20], "max_features": [0.33, 1.0]}, cv=3),
    "GBRT": GridSearchCV(GradientBoostingRegressor(n_estimators=200, subsample=0.8, random_state=SEED),
                         {"learning_rate": [0.03, 0.1], "max_depth": [2, 3]}, cv=3),
}


def grouped_splits(groups):
    out = []
    for r in range(N_REPEATS):
        gkf = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r)
        out += [(r, tr, te) for tr, te in gkf.split(np.zeros(len(groups)), groups=groups)]
    return out


def evaluate(A, F):
    splits = grouped_splits(A.project.values)
    rows, oof, oof_hw, fold_gbrt = [], {}, np.full(len(A), np.nan), []
    for k, (rep, tr, te) in enumerate(splits):
        y_tr, y_te = A.y.values[tr], A.y.values[te]
        preds = {"Planned (no delay)": np.zeros(len(te)),
                 "Reference class (mean)": np.full(len(te), y_tr.mean())}
        sec_mean = A.iloc[tr].groupby("sector_g").y.mean()
        preds["Reference class (sector)"] = A.iloc[te].sector_g.map(sec_mean).fillna(y_tr.mean()).values
        for name, est in MODELS.items():
            m = clone(est).fit(F.iloc[tr], y_tr)
            preds[name] = m.predict(F.iloc[te])
            if name == "GBRT" and rep == 0:
                fold_gbrt.append((te, m.best_estimator_))
                # 90 % interval half-width from grouped inner CV residuals
                inner = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                res = np.zeros(len(tr))
                for itr, ite in inner.split(np.zeros(len(tr)), groups=A.project.values[tr]):
                    mm = clone(m.best_estimator_).fit(F.iloc[tr[itr]], y_tr[itr])
                    res[ite] = np.abs(y_tr[ite] - mm.predict(F.iloc[tr[ite]]))
                n = len(res)
                oof_hw[te] = np.quantile(res, min(1, np.ceil((n + 1) * 0.9) / n), method="higher")
        for name, p in preds.items():
            d_pred = (A.planned_d.values[te] + 1) * np.exp(p) - 1 - A.planned_d.values[te]
            late_te = A.late.values[te]
            sp = []
            for pj in np.unique(A.project.values[te]):
                msk = A.project.values[te] == pj
                if msk.sum() > 5 and np.std(p[msk]) > 0 and np.std(y_te[msk]) > 0:
                    sp.append(spearmanr(p[msk], y_te[msk]).correlation)
            rows.append({"fold": k, "repeat": rep, "model": name,
                         "R2": r2_score(y_te, p), "MAE_log": mean_absolute_error(y_te, p),
                         "MAE_days": mean_absolute_error(A.delta.values[te], d_pred),
                         "AUC_late": roc_auc_score(late_te, p) if np.std(p) > 0 and 0 < late_te.mean() < 1 else 0.5,
                         "spearman_within": float(np.nanmean(sp)) if sp else np.nan})
            if rep == 0:
                oof.setdefault(name, np.full(len(A), np.nan))[te] = p
        print(f"  fold {k + 1}/{len(splits)}", flush=True)
    return pd.DataFrame(rows), oof, oof_hw, fold_gbrt


def summarise(S, n_train, n_test):
    out = {m: {k: {"mean": float(g[k].mean()), "sd": float(g[k].std(ddof=1))}
               for k in ("R2", "MAE_log", "MAE_days", "AUC_late", "spearman_within")}
           for m, g in S.groupby("model")}
    ref = S[S.model == "GBRT"].sort_values("fold")
    tests = []
    for m in S.model.unique():
        if m == "GBRT":
            continue
        o = S[S.model == m].sort_values("fold")
        diff, t, p = corrected_ttest(ref.R2.values, o.R2.values, n_train, n_test)
        dm, _, pm = corrected_ttest(o.MAE_days.values, ref.MAE_days.values, n_train, n_test)
        tests.append({"vs": m, "dR2": diff, "p_R2": p, "dMAE_days": dm, "p_MAE": pm})
    for key in ("p_R2", "p_MAE"):
        adj = holm([t[key] for t in tests])
        for t, a in zip(tests, adj):
            t[key + "_holm"] = float(a)
    return out, tests


# ── network propagation per project ──────────────────────────────────────────
def forward(acts, rels, dur, floor):
    preds = {a: [] for a in acts}
    for p, s, t, l in rels:
        if p in preds and s in preds:
            preds[s].append((p, t, l))
    order, indeg = [], {a: len(preds[a]) for a in acts}
    succs = {a: [] for a in acts}
    for s in acts:
        for p, _, _ in preds[s]:
            succs[p].append(s)
    q = [a for a in acts if indeg[a] == 0]
    while q:
        a = q.pop(); order.append(a)
        for s in succs[a]:
            indeg[s] -= 1
            if indeg[s] == 0:
                q.append(s)
    es, ef = {}, {}
    for a in order:
        lo = floor[a] if np.isfinite(floor[a]) else 0.0
        for p, t, l in preds[a]:
            if t == "FS": lo = max(lo, ef[p] + l)
            elif t == "SS": lo = max(lo, es[p] + l)
            elif t == "FF": lo = max(lo, ef[p] + l - dur[a])
            elif t == "SF": lo = max(lo, es[p] + l - dur[a])
        es[a], ef[a] = lo, lo + dur[a]
    return max(ef.values())


def project_forecasts(A_all, A, oof_gbrt, oof_ref):
    """Propagate durations through each project's baseline network."""
    R = pd.read_csv(DATA / "dslib_relations.csv")
    P = pd.read_csv(DATA / "dslib_projects.csv").set_index("project")
    out = []
    for pj, g_all in A_all.groupby("project"):
        g_mod = A[A.project == pj]
        if len(g_mod) < 0.9 * len(g_all):            # need almost all activities finished & non-milestone
            continue
        acts = list(g_all.id)
        rels = [tuple(r) for r in R[R.project == pj][["pred", "succ", "type", "lag_d"]].values]
        floor = dict(zip(g_all.id, g_all.base_start_off))
        base = dict(zip(g_all.id, g_all.planned_d.clip(lower=0)))
        planned_end = forward(acts, rels, base, floor)
        if abs(planned_end / P.loc[pj, "planned_PD_cpm"] - 1) > 1e-6:
            continue
        # baseline end from the file's dates (consistency filter: CPM must reproduce it)
        file_end = (g_all.base_start_off + g_all.planned_d).max()
        if abs(planned_end / file_end - 1) > 0.01:
            continue
        actual_end = (g_all.actual_start_off + g_all.actual_d).max()
        if not np.isfinite(actual_end):
            continue

        def scen(pred_log):
            d = dict(base)
            idx = g_mod.index
            d.update(dict(zip(g_mod.id, (g_mod.planned_d + 1) * np.exp(pred_log[idx]) - 1)))
            return forward(acts, rels, d, floor)
        actual_dur = dict(base); actual_dur.update(dict(zip(g_all.id, g_all.actual_d.fillna(g_all.planned_d))))
        out.append({"project": pj, "planned_end": planned_end, "actual_end": actual_end,
                    "oracle_end": forward(acts, rels, actual_dur, floor),
                    "gbrt_end": scen(oof_gbrt), "refclass_end": scen(oof_ref),
                    "n_act": len(g_all)})
    D = pd.DataFrame(out)
    for c in ["planned", "oracle", "gbrt", "refclass"]:
        D[f"err_{c}"] = (D[f"{c}_end"] - D.actual_end) / D.planned_end
    return D


if __name__ == "__main__":
    assert self_test(verbose=False)
    A, F = load()
    A_all = pd.read_csv(DATA / "dslib_activities.csv")
    print(f"activities: {len(A)}, projects: {A.project.nunique()}, features: {F.shape[1]}")
    res = {"data": {
        "projects": int(A.project.nunique()), "activities": int(len(A)), "features": int(F.shape[1]),
        "share_late": float(A.late.mean()), "share_on_time": float((A.delta.abs() <= 0.5).mean()),
        "share_early": float((A.delta < -0.5).mean()),
        "median_delta": float(A.delta.median()), "mean_delta": float(A.delta.mean()),
        "y_mean": float(A.y.mean()), "y_sd": float(A.y.std()),
        "category_share": A.category.value_counts(normalize=True).round(4).to_dict(),
        "category_late": A.groupby("category").late.mean().round(4).to_dict(),
        "category_y": A.groupby("category").y.mean().round(4).to_dict(),
        "sector_projects": A.groupby("sector_g").project.nunique().to_dict(),
        "critical_share": float(A.critical.mean()),
        "late_critical": float(A[A.critical == 1].late.mean()), "late_noncritical": float(A[A.critical == 0].late.mean()),
    }}
    # how many parsed projects reproduce the baseline end within 1 %
    P = pd.read_csv(DATA / "dslib_projects.csv").set_index("project")
    be = A_all.groupby("project").apply(lambda x: (x.base_start_off + x.planned_d).max())
    res["data"]["cpm_reproduces_baseline_1pct"] = float(((P.planned_PD_cpm / be - 1).abs() < 0.01).mean())
    res["data"]["projects_parsed"] = int(len(P))

    print("[1] Grouped CV by project ...")
    S, oof, hw, fold_gbrt = evaluate(A, F)
    S.to_csv(RES / "real_cv_scores.csv", index=False)
    n_te = len(A) / N_SPLITS
    summ, tests = summarise(S, len(A) - n_te, n_te)
    res["benchmark"] = {"summary": summ, "tests_vs_GBRT": tests}

    print("[2] Out-of-fold TreeSHAP ...")
    sv = np.zeros(F.shape)
    for te, m in fold_gbrt:
        v, ev = shap_values(m, F.iloc[te].values)
        assert np.abs(v.sum(1) + ev - m.predict(F.iloc[te])).max() < 1e-6
        sv[te] = v
    imp = pd.Series(np.abs(sv).mean(0), index=F.columns).sort_values(ascending=False)
    sign = {c: float(spearmanr(F[c], sv[:, F.columns.get_loc(c)]).correlation) if F[c].std() > 0 else 0.0
            for c in imp.index[:12]}
    res["shap"] = {"top": [{"feature": f, "mean_abs": float(imp[f]), "rho": sign.get(f)} for f in imp.index[:12]],
                   "share_top5": float(imp.iloc[:5].sum() / imp.sum())}
    np.save(RES / "real_shap.npy", sv)

    print("[3] Float-based risk classes vs actual outcomes ...")
    p = oof["GBRT"]
    d_hat = (A.planned_d + 1) * np.exp(p) - 1 - A.planned_d
    d_up = (A.planned_d + 1) * np.exp(p + hw) - 1 - A.planned_d
    tf = A.total_float
    truth = A.delta > tf + 1e-9
    cls = np.where(d_hat > tf, "HIGH", np.where(d_up > tf, "MEDIUM", "LOW"))
    def prf(flag):
        tp = (flag & truth).sum(); fp = (flag & ~truth).sum(); fn = (~flag & truth).sum()
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        return {"flagged": int(flag.sum()), "precision": float(pr), "recall": float(rc),
                "F1": float(2 * pr * rc / max(pr + rc, 1e-12))}
    ref_up = (A.planned_d + 1) * np.exp(oof["Reference class (mean)"]) - 1 - A.planned_d
    res["risk"] = {"true_exceed": int(truth.sum()), "share_true_exceed": float(truth.mean()),
                   "counts": pd.Series(cls).value_counts().to_dict(),
                   "GBRT_HIGH": prf(cls == "HIGH"), "GBRT_HIGH_or_MEDIUM": prf(cls != "LOW"),
                   "critical_only": prf(A.critical.values == 1),
                   "refclass_HIGH": prf(ref_up.values > tf.values),
                   "coverage_90": float(np.mean(np.abs(A.y - p) <= hw))}
    print("[4] Project-level forecasts ...")
    D = project_forecasts(A_all, A, pd.Series(oof["GBRT"], index=A.index), pd.Series(oof["Reference class (mean)"], index=A.index))
    D.to_csv(RES / "real_project_forecasts.csv", index=False)
    def mae(c): return float(D[f"err_{c}"].abs().mean())
    tt = {}
    for c in ["planned", "refclass"]:
        dm, t, pv = (lambda a, b: (float(np.mean(a - b)),) + tuple(__import__("scipy.stats").stats.wilcoxon(a, b)))(
            D[f"err_{c}"].abs().values, D["err_gbrt"].abs().values)
        tt[c] = {"mean_abs_err_diff": dm, "wilcoxon_p": float(pv)}
    res["projects"] = {"n": int(len(D)), "MAE_rel": {c: mae(c) for c in ["planned", "refclass", "gbrt", "oracle"]},
                       "median_actual_overrun_rel": float(((D.actual_end - D.planned_end) / D.planned_end).median()),
                       "share_projects_late": float((D.actual_end > D.planned_end * 1.001).mean()),
                       "corr_gbrt_actual": float(spearmanr(D.gbrt_end / D.planned_end, D.actual_end / D.planned_end).correlation),
                       "wilcoxon_vs_gbrt": tt}
    (RES / "real_results.json").write_text(json.dumps(res, indent=2, default=float))

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    order = ["Planned (no delay)", "Reference class (mean)", "Reference class (sector)", "Ridge", "RF", "GBRT"]
    for a, met, lab in zip(ax, ["R2", "AUC_late"], ["Test $R^2$ of log duration ratio", "AUC (activity finishes late)"]):
        a.boxplot([S[S.model == m][met] for m in order], patch_artist=True,
                  boxprops={"facecolor": "#BFD3EA"}, medianprops={"color": "k"})
        a.set_xticks(range(1, 7)); a.set_xticklabels([o.replace(" (", "\n(") for o in order], fontsize=8)
        a.set_ylabel(lab); a.grid(axis="y", alpha=.3); a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG / "fig_real_cv.png", dpi=200); plt.close()

    top = imp.index[:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    for r, f in enumerate(top):
        j = F.columns.get_loc(f); v = F[f].values
        vn = (v - v.min()) / (np.ptp(v) + 1e-12)
        sc = ax.scatter(sv[:, j], r + np.random.default_rng(r).uniform(-.28, .28, len(v)), c=vn, cmap="coolwarm", s=4, rasterized=True)
    ax.axvline(0, c="k", lw=.7); ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=8)
    ax.set_xlabel("SHAP value (log duration ratio)"); plt.colorbar(sc, ax=ax, fraction=.03, label="feature value (low→high)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG / "fig_real_shap.png", dpi=200); plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    x = (D.actual_end / D.planned_end - 1) * 100
    ax.scatter(x, (D.gbrt_end / D.planned_end - 1) * 100, s=18, c="#2E75B6", label="GBRT (propagated)")
    ax.scatter(x, (D.refclass_end / D.planned_end - 1) * 100, s=18, marker="x", c="#ED7D31", label="Reference class (propagated)")
    lim = [min(x.min(), -10), max(x.max(), 60)]
    ax.plot(lim, lim, "k--", lw=.8); ax.axhline(0, c="grey", lw=.6)
    ax.set_xlabel("Actual project overrun (% of planned duration)"); ax.set_ylabel("Forecast overrun (%)")
    ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG / "fig_real_projects.png", dpi=200); plt.close()
    print(json.dumps({k: res[k] for k in ("projects", "risk")}, indent=1, default=float))
