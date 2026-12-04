"""Writes LaTeX tables and macros for the DSLIB (real-data) part of the paper."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results" / "empirical"
r = json.loads((RES / "real_results.json").read_text())
dy = json.loads((RES / "dynamic_results.json").read_text())


def pf(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


m = {}
d = r["data"]
m.update({"realprojects": d["projects"], "realactivities": f"{d['activities']:,}".replace(",", "{,}"),
          "realfeatures": d["features"], "reallate": f"{100*d['share_late']:.0f}",
          "realontime": f"{100*d['share_on_time']:.0f}", "realearly": f"{100*d['share_early']:.0f}",
          "realmeandelta": f"{d['mean_delta']:.1f}", "realcpmok": f"{100*d['cpm_reproduces_baseline_1pct']:.0f}",
          "realcritshare": f"{100*d['critical_share']:.0f}",
          "reallatecrit": f"{100*d['late_critical']:.0f}", "reallatenoncrit": f"{100*d['late_noncritical']:.0f}",
          "realdesignlate": f"{100*d['category_late']['design_approval']:.0f}",
          "realstructlate": f"{100*d['category_late']['structure']:.0f}"})
b = r["benchmark"]["summary"]
for key, name in [("gbrt", "GBRT"), ("rf", "RF"), ("ridge", "Ridge"), ("planned", "Planned (no delay)"),
                  ("refmean", "Reference class (mean)"), ("refsector", "Reference class (sector)")]:
    m[f"realrtwo{key}"] = f"{b[name]['R2']['mean']:.2f}"
    m[f"realauc{key}"] = f"{b[name]['AUC_late']['mean']:.2f}"
    m[f"realmae{key}"] = f"{b[name]['MAE_days']['mean']:.1f}"
rk = r["risk"]
m.update({"realtrueexceed": rk["true_exceed"], "realshareexceed": f"{100*rk['share_true_exceed']:.1f}",
          "realhighprec": f"{rk['GBRT_HIGH']['precision']:.2f}", "realhighrec": f"{rk['GBRT_HIGH']['recall']:.2f}",
          "realhighfone": f"{rk['GBRT_HIGH']['F1']:.2f}",
          "realcritprec": f"{rk['critical_only']['precision']:.2f}", "realcritrec": f"{rk['critical_only']['recall']:.2f}",
          "realcritfone": f"{rk['critical_only']['F1']:.2f}",
          "realreffone": f"{rk['refclass_HIGH']['F1']:.2f}", "realmhrec": f"{rk['GBRT_HIGH_or_MEDIUM']['recall']:.2f}",
          "realcov": f"{100*rk['coverage_90']:.0f}"})
pj = r["projects"]
m.update({"realnproj": pj["n"], "realprojlate": f"{100*pj['share_projects_late']:.0f}",
          "realprojmedover": f"{100*pj['median_actual_overrun_rel']:.1f}",
          "realpmaeplanned": f"{100*pj['MAE_rel']['planned']:.1f}", "realpmaegbrt": f"{100*pj['MAE_rel']['gbrt']:.1f}",
          "realpmaeref": f"{100*pj['MAE_rel']['refclass']:.1f}", "realpmaeoracle": f"{100*pj['MAE_rel']['oracle']:.1f}"})
for q, tag in [("0.25", "a"), ("0.5", "b")]:
    v = dy[q]
    m[f"dynrem{tag}"] = f"{v['remaining_rows']:,}".replace(",", "{,}")
    m[f"dynn{tag}"] = v["n_projects_forecast"]
    for key, name in [("planned", "Planned"), ("ptd", "Project-to-date ratio"), ("gbrt", "GBRT (static + to-date)"),
                      ("ref", "Reference class"), ("oracle", "Oracle")]:
        m[f"dynp{key}{tag}"] = f"{100*v['project_MAE_rel'][name]:.1f}"
        if name in v["activity"]:
            m[f"dynrtwo{key}{tag}"] = f"{v['activity'][name]['R2']['mean']:.2f}"
            m[f"dynauc{key}{tag}"] = f"{v['activity'][name]['AUC_late']['mean']:.2f}"
sh = r["shap"]["top"]
nice = {"log_proj_duration": "planned project duration", "log_planned_d": "planned activity duration",
        "float_to_duration": "float relative to duration", "log_cost": "activity cost",
        "log_siblings": "number of sibling activities"}
for i, t in enumerate(sh[:3]):
    m[f"realshap{'abc'[i]}"] = nice.get(t["feature"], t["feature"].replace("_", " "))
(RES / "real_macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())) + "\n")

# Table: static benchmark
order = ["Planned (no delay)", "Reference class (mean)", "Reference class (sector)", "Ridge", "RF", "GBRT"]
rows = []
for name in order:
    s = b[name]
    sp = "--" if np.isnan(s["spearman_within"]["mean"]) else f"{s['spearman_within']['mean']:.2f}"
    rows.append(f"{name} & {s['R2']['mean']:.2f} $\\pm$ {s['R2']['sd']:.2f} & {s['MAE_log']['mean']:.3f} & "
                f"{s['MAE_days']['mean']:.1f} & {s['AUC_late']['mean']:.2f} & {sp} \\\\")
t1 = r"""\begin{table}[h]
\centering
\caption{DSLIB, ex-ante prediction of activity duration ratios for unseen projects (grouped cross-validation by project, 5 folds $\times$ 3 repeats). $R^2$ and MAE refer to $\log\frac{\text{actual}+1}{\text{planned}+1}$; MAE (days) to the implied delay; AUC to the classification of late activities; $\rho_{\text{within}}$ is the mean within-project Spearman correlation between prediction and outcome. No model differs significantly from the planned-duration baseline in $R^2$ or MAE (corrected resampled $t$-test, Holm-adjusted $p>0.7$).}
\label{tab:realstatic}
\footnotesize
\begin{tabular}{lccccc}
\toprule
Method & $R^2$ (mean $\pm$ SD) & MAE (log) & MAE (days) & AUC (late) & $\rho_{\text{within}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""
(RES / "tab_realstatic.tex").write_text(t1 + "\n")

# Table: dynamic + project forecasts
rows = []
for name, lab in [("Planned", "Planned durations"), ("Reference class", "Reference class"),
                  ("Project-to-date ratio", "Project-to-date ratio"), ("GBRT (static + to-date)", "GBRT (static + to-date)"),
                  ("Oracle", "Oracle (actual durations)")]:
    cells = []
    for q in ("0.25", "0.5"):
        v = dy[q]
        a = v["activity"].get(name)
        cells += ([f"{a['R2']['mean']:.2f}", f"{a['AUC_late']['mean']:.2f}"] if a else ["--", "--"])
        cells.append(f"{100*v['project_MAE_rel'][name]:.1f}")
    rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
t2 = r"""\begin{table}[h]
\centering
\caption{DSLIB, prediction at a status date (25\% and 50\% of the planned duration) for activities not yet finished, and the resulting project finish forecast after propagation through the baseline network. Activity-level $R^2$ (log ratio) and AUC (late) are means over 15 grouped folds; ``Finish error'' is the mean absolute difference between forecast and actual finish as a percentage of the planned duration. The oracle propagates the actual durations of the remaining activities and shows the error caused by deviations other than durations (e.g.\ start times and sequencing).}
\label{tab:realdynamic}
\footnotesize
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Status at 25\%} & \multicolumn{3}{c}{Status at 50\%} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & $R^2$ & AUC & Finish error (\%) & $R^2$ & AUC & Finish error (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""
(RES / "tab_realdynamic.tex").write_text(t2 + "\n")

# Table: work-type categories
cats = ["design_approval", "procurement", "site_earthwork", "services_mep", "finishing", "envelope", "structure", "other"]
labs = {"design_approval": "Design / approval", "procurement": "Procurement / supply", "site_earthwork": "Site / earthwork",
        "services_mep": "Services (MEP)", "finishing": "Finishing", "envelope": "Envelope", "structure": "Structure",
        "other": "Unclassified"}
rows = [f"{labs[c]} & {100*d['category_share'][c]:.1f} & {100*d['category_late'][c]:.0f} & {d['category_y'][c]:.2f} \\\\" for c in cats]
t3 = r"""\begin{table}[h]
\centering
\caption{DSLIB activities by work type, assigned from multilingual (Dutch, Spanish, English) keywords in the activity names: share of activities, share finishing late, and mean log duration ratio.}
\label{tab:realcat}
\footnotesize
\begin{tabular}{lccc}
\toprule
Work type & Activities (\%) & Late (\%) & Mean log ratio \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""
(RES / "tab_realcat.tex").write_text(t3 + "\n")
print(f"{len(m)} real-data macros written")
