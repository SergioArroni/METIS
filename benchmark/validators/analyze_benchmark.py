"""SDMetrics, SynthEval and synthcity against METIS on the synthetic tables of the generator benchmark.

Usage: analyze_benchmark.py <res_dir> <metis_per_seed.csv> <out.md>

res_dir holds the e5_*.jsonl files written by evaluate_benchmark.py; metis_per_seed.csv is the
por_semilla.csv written by ../models/reaggregate_benchmark.py.
Per dataset: mean score per generator (5 seeds) of each validator, the ranking each one gives,
the agreement between rankings (Spearman) and where the two references end up: real_data (unseen
real rows, the honest ceiling) and bootstrap (resampling of the training part, it copies rows).
Copying is rewarded if bootstrap ends up above real_data.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

RES, METIS_CSV, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

rows = []
for f in sorted(glob.glob(str(RES / "e5_*.jsonl"))):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            rows.append({k: v for k, v in r.items() if not k.startswith("m:")})
oth = pd.DataFrame(rows)
met = pd.read_csv(METIS_CSV).rename(columns={"generator": "generador", "seed": "semilla"})
met["validador"] = "metis"

SCORES = {"metis": ["composite", "fidelity", "privacy"], "sdmetrics": ["quality", "dcr_overfitting"],
          "syntheval": ["all", "u", "p"],
          "synthcity": ["all", "stats", "privacy"]}
GENERAL = {"metis": "composite", "sdmetrics": "quality", "syntheval": "all", "synthcity": "all"}
frames = [met[["dataset", "generador", "semilla", "validador"] + SCORES["metis"]]]
for v in ("sdmetrics", "syntheval", "synthcity"):
    d = oth[oth.validador == v]
    if len(d):
        frames.append(d[["dataset", "generador", "semilla", "validador"] + [c for c in SCORES[v] if c in d.columns]
                        + (["sub_real"] if "sub_real" in d.columns else [])])
df = pd.concat(frames, ignore_index=True)

L = []
w = L.append
w("# Validators on the synthetic tables of the generator benchmark\n")
if "sub_real" in df.columns and df["sub_real"].notna().any():
    w("SynthEval on cardio with training part, holdout and synthetic table subsampled to 10,000 rows (the full tables do not fit in 30 GB).\n")
summary = []
for ds in sorted(df.dataset.unique()):
    d = df[df.dataset == ds]
    tab = {}
    for v, cols in SCORES.items():
        x = d[d.validador == v]
        for c in cols:
            if c in x.columns and x[c].notna().any():
                tab[f"{v}:{c}"] = x.groupby("generador")[c].mean()
    t = pd.DataFrame(tab)
    gen_cols = [f"{v}:{GENERAL[v]}" for v in SCORES if f"{v}:{GENERAL[v]}" in t.columns]
    t = t.sort_values(gen_cols[0], ascending=False)
    w(f"\n## {ds}\n")
    w("| generator | " + " | ".join(t.columns) + " |")
    w("|---|" + "---|" * len(t.columns))
    for g, r in t.iterrows():
        w(f"| {g} | " + " | ".join("—" if pd.isna(x) else f"{x:.3f}" for x in r) + " |")
    w("\nRank of each reference by the overall score (1 = best) and Spearman between rankings:\n")
    w("| validator | n generators | real_data rank | bootstrap rank | bootstrap > real_data |")
    w("|---|---|---|---|---|")
    for c in gen_cols:
        s = t[c].dropna()
        rk = s.rank(ascending=False)
        rb, rr = rk.get("bootstrap"), rk.get("real_data")
        prem = None if rb is None or rr is None else bool(s["bootstrap"] > s["real_data"])
        w(f"| {c} | {len(s)} | {rr if rr is not None else '—'} | {rb if rb is not None else '—'} | "
          f"{'—' if prem is None else ('yes' if prem else 'no')} |")
        summary.append((ds, c, rr, rb, prem))
    w("")
    for i, a in enumerate(gen_cols):
        for b in gen_cols[i + 1:]:
            both = t[[a, b]].dropna()
            if len(both) >= 4:
                rho, p = spearmanr(both[a], both[b])
                w(f"- Spearman {a} vs {b}: ρ = {rho:.2f} (p = {p:.3g}, n = {len(both)})")

w("\n## Summary: is copying rewarded? (bootstrap above real_data in the overall score)\n")
w("| dataset | validator | real_data rank | bootstrap rank | rewards copying |")
w("|---|---|---|---|---|")
for ds, c, rr, rb, prem in summary:
    w(f"| {ds} | {c} | {rr} | {rb} | {'—' if prem is None else ('yes' if prem else 'no')} |")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("written", OUT)
