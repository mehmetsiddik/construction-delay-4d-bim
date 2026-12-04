"""
parse_dslib.py
==============
Builds an activity-level dataset from the DSLIB empirical project library
(Batselier & Vanhoucke, 2015; Vanhoucke, 2023/2024), release v3.4.

The DSLIB files are NOT redistributed. Download DSLIB3.4.zip from
https://github.com/MarioVanhoucke/DSLIB-Dynamic-Scheduling-Empirical-Project-Library/releases
and pass the extracted "DSLIB 3.4" folder as the first argument.

For every construction project with tracking data the script reads
* the baseline schedule (durations, costs, resources, WBS, precedence relations with lags),
* the planner's three-point risk profile (Risk Analysis sheet), and
* the final tracking period (actual start, actual duration, % complete),
then computes CPM quantities on the baseline network and writes one row per
leaf activity to data/dslib_activities.csv plus project metadata to
data/dslib_projects.csv. Units: working days.
"""
import glob
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[2] / "data" / "empirical"
OUT.mkdir(parents=True, exist_ok=True)

DUR_RE = re.compile(r"(-?[\d.,]+)\s*([wdhm]?)")
REL_RE = re.compile(r"^(\d+)\s*(FS|SS|FF|SF)?\s*([+-].*)?$")
REL_RE2 = re.compile(r"^(FS|SS|FF|SF)\s*(\d+)\s*([+-].*)?$")


def to_hours(s, hpd):
    """'5d', '4h', '2w', '3d 4h', '0', numbers -> working hours."""
    if s is None:
        return np.nan
    if isinstance(s, (int, float)):
        return float(s) * hpd
    s = str(s).strip()
    if s in ("", "None"):
        return np.nan
    total, found = 0.0, False
    for num, unit in DUR_RE.findall(s):
        v = float(num.replace(",", "."))
        found = True
        total += v * {"w": 5 * hpd, "d": hpd, "h": 1.0, "m": 1 / 60, "": hpd}[unit]
    return total if found else np.nan


def parse_rel(token, hpd):
    token = token.strip()
    m = REL_RE.match(token) or None
    if m:
        pid, typ, lag = m.group(1), m.group(2) or "FS", m.group(3)
    else:
        m = REL_RE2.match(token)
        if not m:
            return None
        typ, pid, lag = m.group(1), m.group(2), m.group(3)
    lag_h = 0.0
    if lag:
        sign = -1 if lag.strip().startswith("-") else 1
        lag_h = sign * to_hours(lag.strip()[1:], hpd)
    return int(pid), typ, lag_h / hpd


def hours_per_day(wb):
    try:
        rows = list(wb["Agenda"].iter_rows(values_only=True))
        h = sum(1 for r in rows[1:25] if r and r[1] == "Yes")
        return float(h) if h > 0 else 8.0
    except KeyError:
        return 8.0


def tp_sheets(names):
    tps = []
    for s in names:
        m = re.match(r"^(?:Project Control - )?TP(\d+)$", s)
        if m:
            tps.append((int(m.group(1)), s))
    return [s for _, s in sorted(tps)]


def wd_offset(t, t0, hpd):
    """Working-day offset of timestamp t from project start t0 (Mon-Fri calendar,
    day starts at 08:00); holidays are not modelled."""
    t = pd.to_datetime(t, errors="coerce")
    if t is None or pd.isna(t) or pd.isna(t0):
        return np.nan
    t0 = pd.Timestamp(t0)
    days = np.busday_count(t0.date(), t.date())
    frac = min(max((t.hour + t.minute / 60 - 8) / hpd, 0), 1)
    return float(days) + frac


def cpm(acts, rels, dur, floor=None):
    """Forward/backward pass with FS/SS/FF/SF relations and lags (working days).
    acts: list of ids; rels: list of (pred, succ, type, lag); dur: dict id->days."""
    preds = {a: [] for a in acts}
    succs = {a: [] for a in acts}
    for p, s, t, l in rels:
        preds[s].append((p, t, l)); succs[p].append((s, t, l))
    indeg = {a: len(preds[a]) for a in acts}
    order, queue = [], [a for a in acts if indeg[a] == 0]
    while queue:
        a = queue.pop()
        order.append(a)
        for s, _, _ in succs[a]:
            indeg[s] -= 1
            if indeg[s] == 0:
                queue.append(s)
    if len(order) != len(acts):
        return None                                    # cycle
    es, ef = {}, {}
    for a in order:
        lo = floor.get(a, 0.0) if floor else 0.0
        lo = 0.0 if not np.isfinite(lo) else lo
        for p, t, l in preds[a]:
            if t == "FS": lo = max(lo, ef[p] + l)
            elif t == "SS": lo = max(lo, es[p] + l)
            elif t == "FF": lo = max(lo, ef[p] + l - dur[a])
            elif t == "SF": lo = max(lo, es[p] + l - dur[a])
        es[a], ef[a] = lo, lo + dur[a]
    end = max(ef.values()) if ef else 0.0
    ls, lf = {}, {}
    for a in reversed(order):
        hi = end
        for s, t, l in succs[a]:
            if t == "FS": hi = min(hi, ls[s] - l)
            elif t == "SS": hi = min(hi, ls[s] - l + dur[a])
            elif t == "FF": hi = min(hi, lf[s] - l)
            elif t == "SF": hi = min(hi, lf[s] - l + dur[a])
        lf[a], ls[a] = hi, hi - dur[a]
    depth = {}
    for a in order:
        depth[a] = 1 + max((depth[p] for p, _, _ in preds[a]), default=0)
    return {"order": order, "es": es, "ef": ef, "ls": ls, "lf": lf, "end": end,
            "depth": depth, "preds": preds, "succs": succs}


def parse_project(path, meta):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    hpd = hours_per_day(wb)
    tps = tp_sheets(wb.sheetnames)
    if not tps:
        return None, None
    base = [r for r in wb["Baseline Schedule"].iter_rows(min_row=3, values_only=True) if r and r[0] is not None]
    rows = []
    for r in base:
        rows.append({"id": int(r[0]), "name": str(r[1] or ""), "wbs": str(r[2] or ""),
                     "pred_str": r[3], "start": r[5], "end": r[6],
                     "planned_h": to_hours(r[7], hpd), "res_demand": r[8],
                     "res_cost": r[9] or 0, "fixed_cost": r[10] or 0, "total_cost": r[13] or 0})
    b = pd.DataFrame(rows)
    wbs = list(b.wbs)
    b["is_leaf"] = [not any(o != w and o.startswith(w + ".") for o in wbs) for w in wbs]
    b = b[(b.id != 0) & b.is_leaf].copy()
    b["planned_d"] = b.planned_h / hpd
    b["wbs_depth"] = b.wbs.str.count(r"\.") + 1
    b["wbs_parent"] = b.wbs.str.rsplit(".", n=1).str[0]
    b["siblings"] = b.groupby("wbs_parent").id.transform("count")
    b["n_res"] = b.res_demand.fillna("").astype(str).apply(lambda s: len(re.findall(r"\[", s)) or (1 if s.strip() else 0))
    b["res_units"] = b.res_demand.fillna("").astype(str).apply(
        lambda s: sum(float(x) for x in re.findall(r"\[([\d.]+)", s)))

    ids = set(b.id)
    rels, rel_types = [], []
    for a, ps in zip(b.id, b.pred_str):
        if ps is None:
            continue
        for tok in str(ps).split(";"):
            if not tok.strip():
                continue
            pr = parse_rel(tok, hpd)
            if pr and pr[0] in ids:
                rels.append((pr[0], a, pr[1], pr[2])); rel_types.append(pr[1])
    dur = dict(zip(b.id, b.planned_d.fillna(0)))
    t0 = pd.to_datetime(pd.Series([r[5] for r in base]), errors="coerce").min()
    b["base_start_off"] = [wd_offset(t, t0, hpd) for t in b.start]
    floor = dict(zip(b.id, b.base_start_off))
    net = cpm(list(b.id), rels, dur, floor)
    if net is None:
        return None, None

    # risk profile
    risk = {}
    if "Risk Analysis" in wb.sheetnames:
        for r in wb["Risk Analysis"].iter_rows(min_row=3, values_only=True):
            if r and r[0] is not None and r[4] is not None:
                try:
                    risk[int(r[0])] = (str(r[3] or ""), float(r[4]), float(r[5]), float(r[6]))
                except (TypeError, ValueError):
                    pass
    # final tracking period
    last = [r for r in wb[tps[-1]].iter_rows(min_row=5, values_only=True) if r and r[0] is not None]
    track = {}
    proj_actual = np.nan
    for r in last:
        if int(r[0]) == 0:
            proj_actual = to_hours(r[12], hpd) / hpd
            continue
        track[int(r[0])] = {"actual_start_off": wd_offset(r[11], t0, hpd), "actual_start": r[11], "actual_d": to_hours(r[12], hpd) / hpd,
                            "pct": r[20], "status": r[21]}
    proj_planned = to_hours(base[0][7], hpd) / hpd

    b["es"] = b.id.map(net["es"]); b["ef"] = b.id.map(net["ef"])
    b["total_float"] = b.id.map({a: net["ls"][a] - net["es"][a] for a in net["order"]}).clip(lower=0)
    b["critical"] = (b.total_float <= 1e-6).astype(int)
    b["rel_pos"] = b.es / max(net["end"], 1e-9)
    b["net_depth"] = b.id.map(net["depth"])
    b["n_pred"] = b.id.map(lambda a: len(net["preds"][a]))
    b["n_succ"] = b.id.map(lambda a: len(net["succs"][a]))
    b["n_nonfs_pred"] = b.id.map(lambda a: sum(t != "FS" for _, t, _ in net["preds"][a]))
    b["has_lag"] = b.id.map(lambda a: int(any(abs(l) > 0 for _, _, l in net["preds"][a])))
    b["risk_desc"] = b.id.map(lambda a: risk.get(a, ("", np.nan, np.nan, np.nan))[0])
    b["risk_opt"] = b.id.map(lambda a: risk.get(a, ("", np.nan, np.nan, np.nan))[1])
    b["risk_ml"] = b.id.map(lambda a: risk.get(a, ("", np.nan, np.nan, np.nan))[2])
    b["risk_pess"] = b.id.map(lambda a: risk.get(a, ("", np.nan, np.nan, np.nan))[3])
    b["actual_d"] = b.id.map(lambda a: track.get(a, {}).get("actual_d", np.nan))
    b["pct"] = b.id.map(lambda a: track.get(a, {}).get("pct", np.nan))
    b["actual_start"] = b.id.map(lambda a: track.get(a, {}).get("actual_start"))
    b["actual_start_off"] = b.id.map(lambda a: track.get(a, {}).get("actual_start_off", np.nan))
    b["start_month"] = pd.to_datetime(b.start, errors="coerce").dt.month
    b["project"] = meta["Code"]
    pm = {"project": meta["Code"], "name": meta["Project name"], "sector": meta["Sector"],
          "n_leaf": len(b), "n_rel": len(rels), "share_nonFS": np.mean([t != "FS" for t in rel_types]) if rel_types else 0,
          "hpd": hpd, "planned_PD_file": proj_planned, "planned_PD_cpm": net["end"],
          "actual_PD_file": proj_actual, "n_tp": len(tps),
          "SP": meta.get("SP"), "BAC": meta.get("BAC")}
    keep = ["project", "id", "name", "wbs", "wbs_depth", "siblings", "planned_d", "actual_d", "pct",
            "base_start_off", "actual_start_off", "total_cost", "res_cost", "fixed_cost", "n_res", "res_units", "es", "ef", "total_float",
            "critical", "rel_pos", "net_depth", "n_pred", "n_succ", "n_nonfs_pred", "has_lag",
            "risk_desc", "risk_opt", "risk_ml", "risk_pess", "start_month", "start", "actual_start"]
    # relations for later propagation
    rel_df = pd.DataFrame(rels, columns=["pred", "succ", "type", "lag_d"]).assign(project=meta["Code"])
    return (b[keep], pm, rel_df), None


if __name__ == "__main__":
    root = Path(sys.argv[1])
    meta = pd.read_excel(root / "DSLIB_Analysis_Sheet.xlsx", sheet_name="DSLIB", header=2)
    meta = meta[meta["Code"].astype(str).str.match(r"C\d")]
    sel = meta[meta.Sector.astype(str).str.lower().str.startswith("construction")]
    acts, projs, rels, skipped = [], [], [], []
    for _, m in sel.iterrows():
        files = glob.glob(str(root / "Excel" / f"{m.Code} *.xlsx")) + glob.glob(str(root / "Excel" / f"{m.Code}.xlsx"))
        files = [f for f in files if not Path(f).name.startswith("._")]
        if not files:
            skipped.append((m.Code, "no file")); continue
        try:
            res, _ = parse_project(files[0], m)
        except Exception as e:                        # noqa: BLE001
            skipped.append((m.Code, f"error: {e}")); continue
        if res is None:
            skipped.append((m.Code, "no tracking or cyclic network")); continue
        a, p, r = res
        acts.append(a); projs.append(p); rels.append(r)
    A = pd.concat(acts); P = pd.DataFrame(projs); R = pd.concat(rels)
    A.to_csv(OUT / "dslib_activities.csv", index=False)
    P.to_csv(OUT / "dslib_projects.csv", index=False)
    R.to_csv(OUT / "dslib_relations.csv", index=False)
    pd.DataFrame(skipped, columns=["project", "reason"]).to_csv(OUT / "dslib_skipped.csv", index=False)
    print(f"projects parsed: {len(P)}, skipped: {len(skipped)}, leaf activities: {len(A)}")
