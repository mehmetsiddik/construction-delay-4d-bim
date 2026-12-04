"""Redraws the grouped-CV figure from results/real_cv_scores.csv with readable axes."""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = Path(__file__).resolve().parents[2]
S = pd.read_csv(H / "results" / "empirical" / "real_cv_scores.csv")
order = ["Planned (no delay)", "Reference class (mean)", "Reference class (sector)", "Ridge", "RF", "GBRT"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a, met, lab, lim in zip(ax, ["R2", "AUC_late"], ["Test $R^2$ of log duration ratio", "AUC (activity finishes late)"], [(-1, 0.5), (0.35, 0.85)]):
    data = [S[S.model == m][met] for m in order]
    a.boxplot(data, patch_artist=True, boxprops={"facecolor": "#BFD3EA"}, medianprops={"color": "k"})
    a.set_ylim(*lim)
    n_out = sum(int((d < lim[0]).sum()) for d in data)
    if n_out:
        a.text(0.99, 0.02, f"{n_out} fold value(s) below {lim[0]} not shown", transform=a.transAxes, ha="right", fontsize=7)
    a.axhline(0 if met == "R2" else 0.5, c="grey", lw=.6, ls="--")
    a.set_xticks(range(1, 7)); a.set_xticklabels([o.replace(" (", "\n(") for o in order], fontsize=8)
    a.set_ylabel(lab); a.grid(axis="y", alpha=.3); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(H / "figures" / "empirical" / "fig_real_cv.png", dpi=200); plt.close()
