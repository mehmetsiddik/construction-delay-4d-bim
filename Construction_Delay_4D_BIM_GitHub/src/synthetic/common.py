"""
common.py — shared paths, constants and feature engineering for Path B.
All scripts import from here so that every analysis uses one feature set.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
DATA_P = BASE / "data" / "synthetic" / "construction_delay_dataset.csv"
MDL_P = BASE / "results" / "synthetic" / "models"
FIG_P = BASE / "figures" / "synthetic"
BIM_P = BASE / "results" / "synthetic" / "bim"
RES_P = BASE / "results" / "synthetic"
for _p in (MDL_P, FIG_P, BIM_P, RES_P):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGETS = ["delay_weather_days", "delay_labor_days",
           "delay_material_days", "delay_design_days"]
LABELS = ["Weather", "Labour", "Material", "Design"]

PREFIXES = ["mat_", "equip_", "fin_", "env_", "lab_", "imp_",
            "mgmt_", "pol_", "crim_", "pm_"]
PHASE_ORDER = ["Foundation", "Superstructure", "Envelope", "Interior", "Commissioning"]


def likert_columns(df):
    return [c for c in df.columns if any(c.startswith(p) for p in PREFIXES)]


def add_risk_scores(df):
    """Category-level mean Likert scores (recomputed after any perturbation)."""
    df = df.copy()
    df["risk_score_weather"] = df[[c for c in df.columns if c.startswith("env_")]].mean(axis=1)
    df["risk_score_labor"] = df[[c for c in df.columns if c.startswith("lab_")]].mean(axis=1)
    df["risk_score_material"] = df[[c for c in df.columns if c.startswith("mat_")]].mean(axis=1)
    df["risk_score_design"] = df[[c for c in df.columns
                                  if c.startswith("imp_") or c.startswith("pm_")]].mean(axis=1)
    return df


BASE_FEATURES = ["risk_score_weather", "risk_score_labor", "risk_score_material",
                 "risk_score_design", "task_float_days", "change_order",
                 "crew_availability", "rainfall_mm", "temp_deviation_c",
                 "planned_duration_days"]


def build_features(df):
    """Return the 78-column raw (unscaled) feature matrix.
    Scaling is done inside each model pipeline to avoid leakage."""
    df = add_risk_scores(df)
    dummies = pd.get_dummies(df[["task_type", "phase"]], drop_first=True).astype(float)
    X = pd.concat([df[BASE_FEATURES], dummies, df[likert_columns(df)]], axis=1)
    return X.astype(float)


def load():
    df = pd.read_csv(DATA_P)
    return df, build_features(df), df[TARGETS].copy()


# Ground-truth driver sets implied by data/generate_dataset.py (observable
# features only). Used to test whether explanations recover the designed
# data-generating relationships.
def true_driver_sets(columns):
    cols = list(columns)
    pick = lambda pref: [c for c in cols if c.startswith(pref)]
    return {
        "Weather": set(["rainfall_mm", "task_float_days", "risk_score_weather"] + pick("env_")),
        "Labour": set(["crew_availability", "task_float_days", "risk_score_labor"] + pick("lab_")),
        "Material": set(["change_order", "risk_score_material"] + pick("mat_")),
        "Design": set(["change_order", "risk_score_design"] + pick("imp_") + pick("pm_")),
    }


def save_results(section, payload):
    path = RES_P / "results.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[section] = payload
    path.write_text(json.dumps(data, indent=2, default=float))


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test on paired fold scores.
    Returns (mean difference a-b, t, two-sided p)."""
    from scipy import stats
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), np.inf, 0.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(d.mean()), float(t), float(p)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
