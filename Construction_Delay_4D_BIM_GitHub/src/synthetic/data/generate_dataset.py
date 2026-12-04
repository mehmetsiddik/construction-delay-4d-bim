"""
generate_dataset.py
====================
Generates a synthetic but structurally faithful dataset that mirrors the
Rauzana & Dharma (2022) survey instrument (60 risk factors, 5-point Likert)
plus task-level BIM fields required for Path B.

When you obtain the real project data, replace the synthetic rows with your
actual records — every downstream script reads the same CSV schema.

Output: data/construction_delay_dataset.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_TASKS = 300          # simulate 300 construction tasks
OUT_PATH = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "construction_delay_dataset.csv"

# ── 1. Define the 60 Rauzana & Dharma risk factor names ─────────────────────
RISK_FACTORS = {
    # Category → list of factor names (abbreviated)
    "Material": [
        "mat_late_delivery", "mat_quality_issues", "mat_price_fluctuation",
        "mat_shortage_local", "mat_import_delays", "mat_storage_inadequate"
    ],
    "Equipment": [
        "equip_breakdown", "equip_shortage", "equip_obsolete",
        "equip_operator_skill", "equip_maintenance_poor", "equip_fuel_supply"
    ],
    "Financial": [
        "fin_payment_delay", "fin_budget_overrun", "fin_cash_flow",
        "fin_contractor_insolvency", "fin_subcontractor_default", "fin_inflation"
    ],
    "Environmental": [
        "env_rainfall_excess", "env_extreme_heat", "env_flooding",
        "env_soil_conditions", "env_seismic_risk", "env_wind_speed"
    ],
    "Labor": [
        "lab_shortage_skilled", "lab_absenteeism", "lab_low_productivity",
        "lab_strike_action", "lab_safety_incidents", "lab_turnover_high"
    ],
    "Implementation": [
        "imp_scope_changes", "imp_design_errors", "imp_rework_required",
        "imp_poor_coordination", "imp_quality_control", "imp_specification_unclear"
    ],
    "Management": [
        "mgmt_poor_planning", "mgmt_communication_fail", "mgmt_inexperienced_pm",
        "mgmt_subcontractor_mgmt", "mgmt_procurement_delay", "mgmt_site_access"
    ],
    "Political": [
        "pol_permit_delay", "pol_regulation_change", "pol_corruption",
        "pol_land_dispute", "pol_force_majeure", "pol_government_interference"
    ],
    "Criminal": [
        "crim_theft_materials", "crim_vandalism", "crim_fraud",
        "crim_safety_violation", "crim_contract_dispute", "crim_litigation"
    ],
    "ProjectMgmt": [
        "pm_schedule_unrealistic", "pm_risk_not_assessed", "pm_change_orders",
        "pm_documentation_poor", "pm_stakeholder_conflict", "pm_contractor_experience"
    ]
}

ALL_FACTORS = [f for factors in RISK_FACTORS.values() for f in factors]
assert len(ALL_FACTORS) == 60, f"Expected 60 factors, got {len(ALL_FACTORS)}"

# ── 2. Task metadata ─────────────────────────────────────────────────────────
TASK_TYPES = ["Structural", "Architectural", "MEP", "Civil", "Finishing"]
PHASES     = ["Foundation", "Superstructure", "Envelope", "Interior", "Commissioning"]

def make_task_id(i):
    return f"TASK-{i+1:04d}"

def make_ifc_guid():
    """Generate a plausible IFC GUID (22 chars, base64-like)."""
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"
    return "".join(RNG.choice(list(chars), 22))

# ── 3. Synthetic Likert scores with realistic inter-factor correlations ───────
# Environmental factors → drive weather delay
# Labor factors        → drive labor delay
# Material factors     → drive material delay
# Implementation/PM    → drive design delay
# Correlations are induced via shared latent variables.

def correlated_likert(n, mean, std, clip=(1, 5)):
    raw = RNG.normal(mean, std, n)
    return np.clip(np.round(raw), clip[0], clip[1]).astype(int)

latent_weather   = RNG.normal(0, 1, N_TASKS)
latent_labor     = RNG.normal(0, 1, N_TASKS)
latent_material  = RNG.normal(0, 1, N_TASKS)
latent_design    = RNG.normal(0, 1, N_TASKS)

rows = []
for i in range(N_TASKS):
    task = {
        "task_id":       make_task_id(i),
        "ifc_guid":      make_ifc_guid(),
        "task_type":     RNG.choice(TASK_TYPES),
        "phase":         RNG.choice(PHASES),
        "planned_duration_days": int(RNG.integers(3, 45)),
    }

    # Schedule buffer in days (synthetic task attribute; distinct from CPM total float)
    task["task_float_days"] = round(float(RNG.exponential(5)), 1)

    # Change order present
    task["change_order"] = int(RNG.random() < 0.25)

    # Crew availability ratio (0–1)
    task["crew_availability"] = round(float(RNG.beta(7, 2)), 3)

    # Cumulative rainfall in mm over task window
    task["rainfall_mm"] = round(float(np.abs(
        RNG.normal(20 + 30 * latent_weather[i], 15))), 1)

    # Temperature deviation from baseline (°C)
    task["temp_deviation_c"] = round(float(RNG.normal(0, 4)), 1)

    # ── Likert scores per factor (1–5), driven by latent variables ───────
    for factor in RISK_FACTORS["Environmental"]:
        score = 3 + 0.8 * latent_weather[i] + RNG.normal(0, 0.5)
        task[factor] = int(np.clip(round(score), 1, 5))

    for factor in RISK_FACTORS["Labor"]:
        score = 3 + 0.8 * latent_labor[i] + RNG.normal(0, 0.5)
        task[factor] = int(np.clip(round(score), 1, 5))

    for factor in RISK_FACTORS["Material"]:
        score = 3 + 0.8 * latent_material[i] + RNG.normal(0, 0.5)
        task[factor] = int(np.clip(round(score), 1, 5))

    for factor in RISK_FACTORS["Implementation"] + RISK_FACTORS["ProjectMgmt"]:
        score = 3 + 0.8 * latent_design[i] + RNG.normal(0, 0.5)
        task[factor] = int(np.clip(round(score), 1, 5))

    for factor in (RISK_FACTORS["Equipment"] + RISK_FACTORS["Financial"] +
                   RISK_FACTORS["Management"] + RISK_FACTORS["Political"] +
                   RISK_FACTORS["Criminal"]):
        score = 3 + RNG.normal(0, 0.8)
        task[factor] = int(np.clip(round(score), 1, 5))

    # ── Target variables: delay days per category ─────────────────────────
    # Weather delay: driven by rainfall, temp deviation, env Likert
    env_score = np.mean([task[f] for f in RISK_FACTORS["Environmental"]])
    task["delay_weather_days"] = round(max(0,
        2 + 1.5 * latent_weather[i] + 0.3 * task["rainfall_mm"] / 10
        - 0.5 * task["task_float_days"] + RNG.normal(0, 1)), 1)

    # Labor delay: driven by labor Likert, crew availability
    lab_score = np.mean([task[f] for f in RISK_FACTORS["Labor"]])
    task["delay_labor_days"] = round(max(0,
        1 + 2.0 * latent_labor[i] + (1 - task["crew_availability"]) * 5
        - 0.3 * task["task_float_days"] + RNG.normal(0, 1)), 1)

    # Material delay: driven by material Likert, change order
    mat_score = np.mean([task[f] for f in RISK_FACTORS["Material"]])
    task["delay_material_days"] = round(max(0,
        1.5 + 2.2 * latent_material[i] + task["change_order"] * 2
        + RNG.normal(0, 1)), 1)

    # Design delay: driven by implementation/PM Likert, change order
    des_score = np.mean([task[f] for f in RISK_FACTORS["Implementation"]])
    task["delay_design_days"] = round(max(0,
        1 + 1.8 * latent_design[i] + task["change_order"] * 3
        + RNG.normal(0, 1.2)), 1)

    rows.append(task)

df = pd.DataFrame(rows)

# ── 4. Derived feature: actual_duration and slippage ratio ──────────────────
df["total_delay_days"] = (
    df["delay_weather_days"] + df["delay_labor_days"] +
    df["delay_material_days"] + df["delay_design_days"]
)
df["actual_duration_days"] = df["planned_duration_days"] + df["total_delay_days"]
df["delay_ratio"] = (df["total_delay_days"] / df["planned_duration_days"]).round(3)

# ── 5. Save ──────────────────────────────────────────────────────────────────
df.to_csv(OUT_PATH, index=False)
print(f"Dataset saved: {OUT_PATH}")
print(f"Shape: {df.shape}")
print(f"\nDelay summary (days):")
for col in ["delay_weather_days","delay_labor_days","delay_material_days","delay_design_days"]:
    print(f"  {col:30s}  mean={df[col].mean():.2f}  std={df[col].std():.2f}  max={df[col].max():.1f}")
print(f"\nSample task IDs: {df['task_id'].head(3).tolist()}")
print(f"Sample IFC GUIDs: {df['ifc_guid'].head(3).tolist()}")
