"""
bim_integration.py
==================
BIM integration layer (revised).

Changes with respect to the submitted version
---------------------------------------------
1. Uses OUT-OF-FOLD model predictions (models/oof_predictions.csv), not the
   synthetic ground-truth delays, so the risk map reflects what the model
   would actually tell a planner.
2. Replaces the single linear Finish-to-Start chain by an illustrative
   precedence network with parallel trade lanes inside each phase and phase
   gates between phases; Critical Path Method (CPM) forward/backward passes
   give total float per task.
3. Risk classes are defined operationally: a task is HIGH risk when its
   predicted delay exceeds its total float (the delay will propagate), MEDIUM
   when only the upper 90 % prediction bound exceeds the float, LOW otherwise.
   No pseudo-probability is used.
4. Delay propagation reports project overrun correctly (no double counting of
   inherited slippage) and compares predicted against synthetic "true" overrun.
5. Scenario perturbations are applied in raw units and clipped to the range
   observed in training, because tree ensembles cannot extrapolate.

Navisworks: in this study the plugin runs in export mode (JSON colour
overrides + TimeLiner CSV). A live .NET-API path is included for future use
but was NOT executed or validated in the study.
"""
import json
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from common import (BIM_P, DATA_P, FIG_P, LABELS, MDL_P, PHASE_ORDER, SEED, TARGETS,
                    build_features, save_results)

COLOURS = {"HIGH": "#C00000", "MEDIUM": "#ED7D31", "LOW": "#70AD47"}


# ════════════════════════════════════════════════════════════════════════════
class TaskGUIDMapper:
    """task_id -> IFC GlobalId. Dataset mode (used here) or IFC mode (ifcopenshell)."""

    def __init__(self, ifc_path=None):
        self.ifc_path, self.mapping = ifc_path, {}

    def build_from_dataset(self, df):
        self.mapping = dict(zip(df["task_id"], df["ifc_guid"]))
        return self.mapping

    def build_from_ifc(self):
        import ifcopenshell                         # optional dependency
        ifc = ifcopenshell.open(self.ifc_path)
        self.mapping = {t.Name or f"TASK-{t.id()}": t.GlobalId for t in ifc.by_type("IfcTask")}
        return self.mapping

    def enrich(self, df):
        out = df.copy()
        out["ifc_guid"] = out["task_id"].map(self.mapping)
        assert out["ifc_guid"].notna().all(), "unmapped tasks"
        return out


# ════════════════════════════════════════════════════════════════════════════
class ScheduleNetwork:
    """Illustrative precedence network: within each phase, tasks of the same
    trade (task_type) form a Finish-to-Start lane; lanes run in parallel; every
    lane of phase k+1 starts after all lanes of phase k have finished."""

    def __init__(self, df):
        self.df = df.set_index("task_id")
        self.order, self.preds = [], {}
        prev_ends = []
        for ph in PHASE_ORDER:
            sub = df[df.phase == ph]
            ends = []
            for tt, lane in sub.groupby("task_type", sort=True):
                ids = list(lane.sort_values("task_id")["task_id"])
                for k, tid in enumerate(ids):
                    self.preds[tid] = list(prev_ends) if k == 0 else [ids[k - 1]]
                    self.order.append(tid)
                ends.append(ids[-1])
            prev_ends = ends
        self.succs = {t: [] for t in self.order}
        for t, ps in self.preds.items():
            for p in ps:
                self.succs[p].append(t)
        self.n_edges = sum(len(v) for v in self.preds.values())

    def forward(self, extra=None):
        dur = self.df["planned_duration_days"].astype(float)
        if extra is not None:
            dur = dur + pd.Series(extra, index=self.df.index).clip(lower=0)
        es, ef = {}, {}
        for t in self.order:
            es[t] = max((ef[p] for p in self.preds[t]), default=0.0)
            ef[t] = es[t] + dur[t]
        return pd.Series(es), pd.Series(ef)

    def cpm(self):
        es, ef = self.forward()
        end = ef.max()
        dur = self.df["planned_duration_days"].astype(float)
        lf, ls = {}, {}
        for t in reversed(self.order):
            lf[t] = min((ls[s] for s in self.succs[t]), default=end)
            ls[t] = lf[t] - dur[t]
        tf = pd.Series(ls) - es
        return pd.DataFrame({"ES": es, "EF": ef, "LS": pd.Series(ls), "LF": pd.Series(lf),
                             "total_float": tf.round(6)}).loc[self.order], end


def propagate(net, delays):
    """Forward pass with delays; returns per-task table and project overrun."""
    es0, ef0 = net.forward()
    es1, ef1 = net.forward(delays)
    tab = pd.DataFrame({"planned_start": es0, "planned_finish": ef0,
                        "forecast_start": es1, "forecast_finish": ef1})
    tab["direct_delay"] = pd.Series(delays).clip(lower=0)
    tab["inherited_slip"] = tab.forecast_start - tab.planned_start
    return tab.loc[net.order], float(ef1.max() - ef0.max())


# ════════════════════════════════════════════════════════════════════════════
class RiskEncoder:
    """Float-consumption risk classes using predicted delay and its 90 % upper bound."""

    def classify(self, pred, upper, total_float):
        if pred > total_float:
            return "HIGH"
        if upper > total_float:
            return "MEDIUM"
        return "LOW"

    def encode(self, df):
        out = df.copy()
        out["risk_level"] = [self.classify(p, u, f) for p, u, f in
                             zip(out.pred_total, out.upper_total, out.total_float)]
        out["colour_hex"] = out.risk_level.map(COLOURS)
        return out


# ════════════════════════════════════════════════════════════════════════════
class NavisworksPlugin:
    """Export mode (used in this study): writes appearance overrides keyed by IFC
    GlobalId and a TimeLiner-compatible CSV. `apply_live` is a template for the
    Navisworks .NET API via pythonnet and was not executed in this study."""

    def export_overrides(self, df):
        recs = [{"task_id": r.task_id, "ifc_guid": r.ifc_guid, "risk_level": r.risk_level,
                 "colour_hex": r.colour_hex} for r in df.itertuples()]
        (BIM_P / "navisworks_colour_overrides.json").write_text(json.dumps(recs, indent=1))

    def export_timeliner(self, df, start="2025-01-06"):
        t0 = datetime.strptime(start, "%Y-%m-%d")
        d = lambda x: (t0 + timedelta(days=float(x))).strftime("%d/%m/%Y")
        tl = pd.DataFrame({
            "Name": df.task_id, "IFC GlobalId": df.ifc_guid,
            "Planned Start": df.planned_start.map(d), "Planned End": df.planned_finish.map(d),
            "Forecast Start": df.forecast_start.map(d), "Forecast End": df.forecast_finish.map(d),
            "Task Type": "Construct", "Risk Level": df.risk_level})
        tl.to_csv(BIM_P / "timeliner_4d_schedule.csv", index=False)

    @staticmethod
    def apply_live(doc, overrides):                  # pragma: no cover  (not executed)
        import clr                                   # pythonnet
        clr.AddReference("Autodesk.Navisworks.Api")
        from Autodesk.Navisworks.Api import Color, ModelItemCollection, Search, SearchCondition, VariantData
        for rec in overrides:
            s = Search()
            s.Selection.SelectAll()
            s.SearchConditions.Add(SearchCondition.HasPropertyByDisplayName("IFC", "GlobalId")
                                   .EqualValue(VariantData.FromDisplayString(rec["ifc_guid"])))
            items = ModelItemCollection(); items.AddRange(s.FindAll(doc, False))
            h = rec["colour_hex"]
            doc.Models.OverridePermanentColor(items, Color(int(h[1:3], 16) / 255,
                                                           int(h[3:5], 16) / 255, int(h[5:7], 16) / 255))


# ════════════════════════════════════════════════════════════════════════════
GRID = {"m__learning_rate": [0.03, 0.1], "m__max_depth": [2, 3]}


class ScenarioSimulator:
    """What-if analysis with GBRT models fitted on all tasks."""

    SCENARIOS = {
        "Baseline": {},
        "Heavy rainfall": {"rain_x": 1.5, "env_plus": 1},
        "Labour shortage": {"crew_minus": 0.20, "lab_plus": 1},
        "Supply disruption": {"mat_plus": 1},
        "Design instability": {"co_all": True, "imp_plus": 1},
        "Combined stress": {"rain_x": 1.5, "env_plus": 1, "crew_minus": 0.20, "lab_plus": 1,
                            "mat_plus": 1, "co_all": True, "imp_plus": 1},
    }

    def __init__(self, df):
        self.df = df
        self.X = build_features(df)
        self.lo, self.hi = self.X.min(), self.X.max()
        self.models = {}
        for tgt, lab in zip(TARGETS, LABELS):
            base = Pipeline([("scale", MinMaxScaler()),
                             ("m", GradientBoostingRegressor(n_estimators=200, subsample=0.8, random_state=SEED))])
            gs = GridSearchCV(base, GRID, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2", n_jobs=2)
            self.models[lab] = gs.fit(self.X, df[tgt]).best_estimator_

    def perturb(self, s):
        d = self.df.copy()
        def bump(prefixes, k):
            for c in [c for c in d.columns if any(c.startswith(p) for p in prefixes)]:
                d[c] = (d[c] + k).clip(1, 5)
        if "rain_x" in s: d["rainfall_mm"] = d["rainfall_mm"] * s["rain_x"]
        if "env_plus" in s: bump(["env_"], s["env_plus"])
        if "crew_minus" in s: d["crew_availability"] = d["crew_availability"] - s["crew_minus"]
        if "lab_plus" in s: bump(["lab_"], s["lab_plus"])
        if "mat_plus" in s: bump(["mat_"], s["mat_plus"])
        if "imp_plus" in s: bump(["imp_", "pm_"], s["imp_plus"])
        if s.get("co_all"): d["change_order"] = 1
        X = build_features(d)
        clipped = float(((X < self.lo) | (X > self.hi)).values.mean())
        return X.clip(self.lo, self.hi, axis=1), clipped

    def run(self, net, floats):
        base_pred = {lab: np.clip(m.predict(self.X), 0, None) for lab, m in self.models.items()}
        rows = []
        for name, s in self.SCENARIOS.items():
            Xs, clipped = self.perturb(s)
            pred = {lab: np.clip(m.predict(Xs), 0, None) for lab, m in self.models.items()}
            total = sum(pred.values())
            _, overrun = propagate(net, dict(zip(self.df.task_id, total)))
            rows.append({"Scenario": name,
                         **{f"d_{lab}": float((pred[lab] - base_pred[lab]).mean()) for lab in LABELS},
                         "tasks_delay_gt_float": int((total > floats).sum()),
                         "project_overrun_days": overrun, "share_values_clipped": clipped})
        return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════════════════
def fig_risk(enr):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, col, ttl in zip(axes, ["phase", "task_type"], ["(a) by phase", "(b) by task type"]):
        ct = pd.crosstab(enr[col], enr.risk_level).reindex(columns=["HIGH", "MEDIUM", "LOW"], fill_value=0)
        if col == "phase":
            ct = ct.reindex(PHASE_ORDER)
        bottom = np.zeros(len(ct))
        for r in ["HIGH", "MEDIUM", "LOW"]:
            ax.bar(ct.index, ct[r], bottom=bottom, color=COLOURS[r], label=r, edgecolor="white")
            bottom += ct[r].values
        ax.set_title(f"Risk classes {ttl}", fontweight="bold"); ax.set_ylabel("Tasks")
        ax.tick_params(axis="x", rotation=20); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend()
    plt.tight_layout(); plt.savefig(FIG_P / "fig_bim_risk_distribution.png", dpi=200); plt.close()


def fig_scenarios(sc):
    data = sc[[f"d_{l}" for l in LABELS]].values
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(data, cmap="Reds", aspect="auto", vmin=min(0, data.min()))
    ax.set_xticks(range(4)); ax.set_xticklabels(LABELS)
    ax.set_yticks(range(len(sc))); ax.set_yticklabels(sc.Scenario)
    for i in range(data.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{data[i, j]:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if data[i, j] > data.max() * .6 else "black")
    plt.colorbar(im, ax=ax, label="mean change in predicted delay (days/task)")
    plt.tight_layout(); plt.savefig(FIG_P / "fig_bim_scenario_heatmap.png", dpi=200); plt.close()


def fig_gantt(enr, phase="Superstructure"):
    d = enr[enr.phase == phase].sort_values(["task_type", "task_id"])
    fig, ax = plt.subplots(figsize=(11, 9))
    for i, r in enumerate(d.itertuples()):
        ax.barh(i + .2, r.planned_finish - r.planned_start, left=r.planned_start, height=.35, color="#9DB9DC")
        ax.barh(i - .2, r.forecast_finish - r.forecast_start, left=r.forecast_start, height=.35,
                color=COLOURS[r.risk_level])
    ax.set_yticks(range(len(d))); ax.set_yticklabels([f"{a} ({b})" for a, b in zip(d.task_id, d.task_type)], fontsize=5)
    ax.invert_yaxis(); ax.set_xlabel("Project day")
    ax.set_title(f"{phase} phase: planned (light blue) vs. forecast schedule coloured by risk class",
                 fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG_P / "fig_bim_cascade_gantt.png", dpi=200); plt.close()


# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    df = pd.read_csv(DATA_P)
    oof = pd.read_csv(MDL_P / "oof_predictions.csv")

    net = ScheduleNetwork(df)
    cpm, planned_end = net.cpm()
    mapper = TaskGUIDMapper(); mapper.build_from_dataset(df)
    enr = mapper.enrich(df[["task_id", "task_type", "phase", "planned_duration_days"]].merge(oof, on="task_id"))
    enr["pred_total"] = enr[[f"pred_{l.lower()}" for l in LABELS]].sum(1)
    enr["true_total"] = enr[[f"true_{l.lower()}" for l in LABELS]].sum(1)
    enr["upper_total"] = enr.pred_total + np.sqrt((enr[[f"hw_{l.lower()}" for l in LABELS]] ** 2).sum(1))
    enr = enr.merge(cpm[["total_float"]], left_on="task_id", right_index=True)
    enr = RiskEncoder().encode(enr)

    tab_p, overrun_pred = propagate(net, dict(zip(enr.task_id, enr.pred_total)))
    tab_t, overrun_true = propagate(net, dict(zip(enr.task_id, enr.true_total)))
    enr = enr.merge(tab_p, left_on="task_id", right_index=True)

    # does the HIGH class identify tasks whose synthetic delay actually exceeds float?
    truth = enr.true_total > enr.total_float
    flag = enr.risk_level == "HIGH"
    flag_mh = enr.risk_level.isin(["HIGH", "MEDIUM"])
    crit = enr.total_float <= 1e-6

    plugin = NavisworksPlugin()
    plugin.export_overrides(enr)
    plugin.export_timeliner(enr)
    enr.to_csv(BIM_P / "enriched_predictions.csv", index=False)
    tab_p.to_csv(BIM_P / "cascade_propagation.csv")

    sim = ScenarioSimulator(df)
    sc = sim.run(net, enr.set_index("task_id").loc[df.task_id, "total_float"].values)
    sc.to_csv(BIM_P / "scenario_comparison_summary.csv", index=False)

    fig_risk(enr); fig_scenarios(sc); fig_gantt(enr)

    res = {
        "network": {"tasks": len(net.order), "edges": net.n_edges, "lanes_per_phase": 5,
                    "planned_duration_days": float(planned_end),
                    "critical_tasks": int(crit.sum()),
                    "float_median": float(enr.total_float.median()),
                    "float_p90": float(enr.total_float.quantile(.9))},
        "risk_counts": enr.risk_level.value_counts().reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0).to_dict(),
        "risk_counts_critical": enr[crit].risk_level.value_counts().to_dict(),
        "high_vs_truth": {"true_exceed": int(truth.sum()),
                          "precision_HIGH": float((truth & flag).sum() / max(flag.sum(), 1)),
                          "recall_HIGH": float((truth & flag).sum() / max(truth.sum(), 1)),
                          "recall_HIGH_or_MEDIUM": float((truth & flag_mh).sum() / max(truth.sum(), 1))},
        "propagation": {"sum_direct_pred": float(enr.pred_total.sum()),
                        "sum_direct_true": float(enr.true_total.sum()),
                        "overrun_pred": overrun_pred, "overrun_true": overrun_true,
                        "overrun_linear_chain_pred": float(enr.pred_total.sum()),
                        "tasks_with_inherited_slip": int((tab_p.inherited_slip > 1e-6).sum()),
                        "critical_path_delay_pred": float(enr[crit].pred_total.sum())},
        "scenarios": sc.round(3).to_dict(orient="records"),
        "total_delay_mae_task": float((enr.pred_total - enr.true_total).abs().mean()),
    }
    save_results("bim", res)
    print(json.dumps(res, indent=1, default=float))
