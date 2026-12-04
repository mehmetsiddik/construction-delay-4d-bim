"""
make_tables.py — writes LaTeX tables and \\newcommand macros from
results/results.json so that every number in the manuscript is generated,
not typed. Output: results/tables.tex and results/macros.tex
"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
R = json.loads((BASE / "results" / "synthetic" / "results.json").read_text())
L = ["Weather", "Labour", "Material", "Design"]
MODELS = ["RBF-SVR", "Linear SVR", "MLP", "DT", "RF", "GBRT"]
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


out = []

# ── Table: data summary ─────────────────────────────────────────────────────
d = R["data"]
rows = [f"{l} & {d['target_mean'][l]:.2f} & {d['target_sd'][l]:.2f} & {100*d['share_zero'][l]:.0f} & "
        + " & ".join(f"{d['pearson'][l][m]:.2f}" for m in L) + r" \\" for l in L]
out.append(r"""\begin{table}[h]
\centering
\caption{Synthetic delay targets (300 tasks): mean, standard deviation, share of zero-delay tasks and Pearson correlations between delay categories.}
\label{tab:data}
\begin{tabular}{lrrrrrrr}
\toprule
Target (days) & Mean & SD & Zero (\%) & Weather & Labour & Material & Design \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ── Table: benchmark ────────────────────────────────────────────────────────
S = R["benchmark"]["summary"]
T = {l: {t["vs"]: t for t in R["benchmark"]["tests_vs_GBRT"][l]} for l in L}
body = []
for l in L:
    best = max(MODELS, key=lambda m: S[l][m]["R2"]["mean"])
    for i, m in enumerate(MODELS):
        s = S[l][m]
        r2 = f"{s['R2']['mean']:.3f} $\\pm$ {s['R2']['sd']:.3f}"
        if m == best:
            r2 = r"\textbf{" + r2 + "}"
        test = "--" if m == "GBRT" else f"{T[l][m]['dR2']:+.3f} ({pfmt(T[l][m]['p_holm'])})"
        lab = rf"\multirow{{6}}{{*}}{{{l}}}" if i == 0 else ""
        body.append(f"{lab} & {m} & {r2} & {s['RMSE']['mean']:.2f} & {s['MAE']['mean']:.2f} & {test} \\\\")
    body.append(r"\midrule" if l != L[-1] else "")
out.append(r"""\begin{table}[h]
\centering
\caption{Nested, repeated cross-validation results (5 folds $\times$ 3 repeats; inner 3-fold grid search). Values are means over the 15 outer test folds. The last column gives the difference in $R^2$ between GBRT and the model in the row (positive = GBRT better) and, in brackets, the Holm-adjusted $p$-value of the corrected resampled $t$-test. The best mean $R^2$ per target is in bold.}
\label{tab:benchmark}
\footnotesize
\begin{tabular}{llcccc}
\toprule
Target & Model & $R^2$ (mean $\pm$ SD) & RMSE (d) & MAE (d) & $\Delta R^2$ GBRT$-$model ($p_{\mathrm{Holm}}$) \\
\midrule
""" + "\n".join(b for b in body if b) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ── Table: ensembles and joint ──────────────────────────────────────────────
E = R["ensembles"]["summary"]; TE = {l: {t["vs"]: t for t in R["ensembles"]["tests_vs_GBRT"][l]} for l in L}
J = R["joint_vs_independent"]["summary"]; TJ = {l: R["joint_vs_independent"]["tests"][l][0] for l in L}
cell = lambda s: f"{s['R2']['mean']:.3f} $\\pm$ {s['R2']['sd']:.3f}"
rows = []
for l in L:
    rows.append(f"{l} & {cell(E[l]['GBRT'])} & " +
                " & ".join(f"{cell(E[l][m])} ({pfmt(TE[l][m]['p_holm'])})" for m in ["Stacking", "Blending", "Voting"])
                + r" \\")
rows2 = [f"{l} & {cell(J[l]['RF-independent'])} & {cell(J[l]['RF-joint'])} & {TJ[l]['dR2']:+.3f} & {pfmt(TJ[l]['p'])} \\\\" for l in L]
out.append(r"""\begin{table}[h]
\centering
\caption{(a) Ensemble strategies with an identical base-learner set (RF, GBRT, RBF-SVR, MLP) compared with the single GBRT; brackets: Holm-adjusted $p$ of the corrected resampled $t$-test against GBRT. (b) A single native multi-output Random Forest (joint) versus four independent Random Forests with identical hyper-parameters. Test $R^2$, mean $\pm$ SD over 15 outer folds.}
\label{tab:ensembles}
\footnotesize
\begin{tabular}{lcccc}
\multicolumn{5}{l}{(a) Ensembles} \\
\toprule
Target & GBRT & Stacking & Blending & Voting \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{0.6em}
\begin{tabular}{lcccc}
\multicolumn{5}{l}{(b) Joint versus independent modelling} \\
\toprule
Target & Independent RF & Joint RF & $\Delta R^2$ (joint$-$indep.) & $p$ \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ── Table: SHAP fidelity ────────────────────────────────────────────────────
SH = R["shap"]["per_target"]
nice = {"task_float_days": "task float", "risk_score_weather": "RS\\_weather", "rainfall_mm": "rainfall",
        "risk_score_labor": "RS\\_labour", "crew_availability": "crew availability",
        "risk_score_material": "RS\\_material", "change_order": "change order",
        "risk_score_design": "RS\\_design"}
nm = lambda f: nice.get(f, f.replace("_", "\\_"))
rows = []
for l in L:
    s = SH[l]
    top3 = ", ".join(f"{nm(t['feature'])} ({t['mean_abs_shap']:.2f})" for t in s["top10"][:3])
    sg = "; ".join(f"{nm(k)}: {v:+.2f}" for k, v in s["spearman_value_vs_shap"].items())
    rows.append(f"{l} & {top3} & {100*s['share_on_true_drivers']:.0f} & {s['precision_at_10']:.1f} & {sg} \\\\")
out.append(r"""\begin{table}[h]
\centering
\caption{Explanation fidelity against the known data-generating process. Top-3 features by mean $|$SHAP$|$ (days); share of total mean $|$SHAP$|$ attributed to the designed driver set; precision of the top-10 features; Spearman correlation between the value of each designed driver and its SHAP value (sign should match the generating equation).}
\label{tab:shap}
\footnotesize
\begin{tabular}{p{1.3cm}p{4.4cm}ccp{4.6cm}}
\toprule
Target & Top-3 features (mean $|$SHAP$|$, d) & Share on true drivers (\%) & P@10 & Direction check (Spearman $\rho$) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# ── Table: scenarios ────────────────────────────────────────────────────────
B = R["bim"]
rows = [f"{s['Scenario']} & " + " & ".join(f"{s['d_'+l]:+.2f}" for l in L)
        + f" & {s['tasks_delay_gt_float']} & {s['project_overrun_days']:.0f} & {100*s['share_values_clipped']:.1f} \\\\"
        for s in B["scenarios"]]
out.append(r"""\begin{table}[h]
\centering
\caption{What-if scenarios. Mean change in predicted delay per task (days) relative to the baseline, number of tasks whose predicted delay exceeds their total float, forecast project overrun from network propagation, and share of perturbed feature values clipped to the training range.}
\label{tab:scenarios}
\footnotesize
\begin{tabular}{lrrrrrrr}
\toprule
Scenario & $\Delta$Weather & $\Delta$Labour & $\Delta$Material & $\Delta$Design & Delay $>$ float & Overrun (d) & Clipped (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

for name, tex in zip(["tab_data", "tab_benchmark", "tab_ensembles", "tab_shap", "tab_scenarios"], out):
    (BASE / "results" / "synthetic" / f"{name}.tex").write_text(tex + "\n")

# ── macros ──────────────────────────────────────────────────────────────────
m = {}
for l in L:
    k = l.lower()
    m[f"rtwo{k}gbrt"] = f3(S[l]["GBRT"]["R2"]["mean"])
    m[f"rtwo{k}rf"] = f3(S[l]["RF"]["R2"]["mean"])
    m[f"cov{k}"] = f"{100*R['intervals'][l]['coverage']:.0f}"
    m[f"width{k}"] = f"{R['intervals'][l]['mean_width']:.1f}"
    m[f"share{k}"] = f"{100*SH[l]['share_on_true_drivers']:.0f}"
    m[f"corrjoint{k}"] = f"{TJ[l]['dR2']:+.3f}"
    w = SH[l]["waterfall"]
    m[f"wfbase{k}"] = f2(w["base"]); m[f"wfpred{k}"] = f2(w["prediction"])
for a, b in [("Weather", "Labour"), ("Material", "Design"), ("Labour", "Material")]:
    m[f"corr{a.lower()}{b.lower()}"] = f2(d["pearson"][a][b])
net, pr, hv = B["network"], B["propagation"], B["high_vs_truth"]
m.update({
    "ntasks": str(d["n_tasks"]), "nfeatures": str(d["n_features"]),
    "netedges": str(net["edges"]), "netduration": f"{net['planned_duration_days']:.0f}",
    "ncritical": str(net["critical_tasks"]), "floatmedian": f"{net['float_median']:.0f}",
    "floatpninety": f"{net['float_p90']:.0f}",
    "nhigh": str(B["risk_counts"]["HIGH"]), "nmedium": str(B["risk_counts"]["MEDIUM"]),
    "nlow": str(B["risk_counts"]["LOW"]), "ntrueexceed": str(hv["true_exceed"]),
    "prechigh": f2(hv["precision_HIGH"]), "rechigh": f2(hv["recall_HIGH"]),
    "recmh": f2(hv["recall_HIGH_or_MEDIUM"]),
    "sumdirectpred": f"{pr['sum_direct_pred']:.0f}", "sumdirecttrue": f"{pr['sum_direct_true']:.0f}",
    "overrunpred": f"{pr['overrun_pred']:.0f}", "overruntrue": f"{pr['overrun_true']:.0f}",
    "overrunerr": f"{100*abs(pr['overrun_pred']-pr['overrun_true'])/pr['overrun_true']:.1f}",
    "absorbedshare": f"{100*(1-pr['overrun_pred']/pr['sum_direct_pred']):.0f}",
    "reachshare": f"{100*pr['overrun_pred']/pr['sum_direct_pred']:.0f}",
    "ninherited": str(pr["tasks_with_inherited_slip"]),
    "taskmae": f2(B["total_delay_mae_task"]),
})
sc = {s["Scenario"]: s for s in B["scenarios"]}
m["overrunbaseline"] = f"{sc['Baseline']['project_overrun_days']:.0f}"
m["overruncombined"] = f"{sc['Combined stress']['project_overrun_days']:.0f}"
m["highbaseline"] = str(sc["Baseline"]["tasks_delay_gt_float"])
m["highcombined"] = str(sc["Combined stress"]["tasks_delay_gt_float"])
(BASE / "results" / "synthetic" / "macros.tex").write_text(
    "% generated by make_tables.py — do not edit by hand\n" +
    "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())) + "\n")
print(f"tables and macros.tex written ({len(m)} macros)")
