"""Option B: a warning separate from the score when a metric leaves its calibrated band.

Usage: analyze_warning.py <res_dir> <res_estudio_dir> <cache_dir> <out.md>

The warning only uses what METIS already has in production, the calibration on the real table itself (not
the clean tables of the bank).  For each calibratable fidelity and privacy metric, its upper anchor comes
from the iterations of an unseen real third against the training third (``upper_mean``, ``upper_sd``).
A table gets a warning on metric m if

    z_m = (upper_mean − value) / max(upper_sd, SD_FLOOR) ≥ K

that is, if the metric falls K standard deviations below what another real sample gives.

For K = 3, 4, 5, 6 it counts:
  warned clean       clean tables (out of 20) with some warning
  warned defects     defects whose warning fires in most of the 5 samples (median of max z_m ≥ K)
  recovered          defects that no score sees (z ≥ 3 against the clean tables) and the warning does
and which metrics warn on the clean tables.
"""

from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RES, REST, CACHE, OUT = (Path(a) for a in sys.argv[1:5])
SD_FLOOR, ZD = 0.005, 3.0
KS = (3.0, 4.0, 5.0, 6.0)
KEY = ["dataset", "muestra", "defecto"]
NOTES = ["composite", "fidelity", "utility", "privacy", "validez"]


def read(pattern):
    rows = []
    for f in sorted(glob.glob(str(pattern))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error") and r.get("validador", "metis") == "metis":
                rows.append(r)
    return rows


recs = []
for r in read(RES / "metis.jsonl") + read(REST / "metis_est_*.jsonl"):
    d = {k: r[k] for k in KEY}
    d.update({s: r.get(s) for s in NOTES})
    d["metricas"] = r.get("metricas") or {}
    recs.append(d)
DF = pd.DataFrame(recs).drop_duplicates(KEY).reset_index(drop=True)
DATASETS = sorted(DF.dataset.unique())


def bounds_of(ds):
    files = sorted(CACHE.glob(f"bounds_banco3_{ds}_calibration_*.json"), key=lambda p: p.stat().st_mtime)
    files = [f for f in files if "_plano_" not in f.name]
    assert files, f"no calibration for {ds}"
    b = json.load(open(files[-1], encoding="utf-8"))
    return files[-1].name, {m: e for m, e in b["bounds"].items()
                            if e.get("calibratable") and e.get("family") in ("fidelity", "privacy")}


BOUNDS = {ds: bounds_of(ds) for ds in DATASETS}


def zw(row):
    """{metric: z_m} of a table."""
    b = BOUNDS[row.dataset][1]
    return {m: (e["upper_mean"] - v) / max(e["upper_sd"], SD_FLOOR)
            for m, e in b.items() if (v := row.metricas.get(m)) is not None and np.isfinite(v)}


DF["z"] = [zw(r) for r in DF.itertuples()]
DF["zmax"] = [max(z.values(), default=-np.inf) for z in DF.z]


def z_notes(ds):
    """{defect: highest z (against the clean tables, median over the samples) among the scores}."""
    d = DF[DF.dataset == ds]
    out = {}
    for col in NOTES:
        g = d[d.defecto == "bueno"][col].astype(float).dropna()
        if len(g) < 3:
            continue
        mu, sd = g.mean(), max(g.std(ddof=1), SD_FLOOR)
        for n, x in d[d.defecto != "bueno"].groupby("defecto"):
            if x[col].notna().any():
                out[n] = max(out.get(n, -np.inf), float(np.median((mu - x[col].astype(float).dropna()) / sd)))
    return out


ZN = {ds: z_notes(ds) for ds in DATASETS}

L = [__doc__.split("Usage:")[0].strip(), ""]
w = L.append
w("Calibrations: " + ", ".join(f"{ds} `{BOUNDS[ds][0]}` ({len(BOUNDS[ds][1])} metrics)" for ds in DATASETS) + "\n")
w("## Summary per K\n")
w("| K | warned clean | warned defects | defects seen by a score or the warning | recovered |")
w("|---|---|---|---|---|")
detail = {}
for K in KS:
    goods = DF[DF.defecto == "bueno"]
    n_goods = int((goods.zmax >= K).sum())
    n_def = n_any = 0
    rec = []
    for ds in DATASETS:
        d = DF[(DF.dataset == ds) & (DF.defecto != "bueno")]
        for n, x in d.groupby("defecto"):
            av = float(np.median(x.zmax)) >= K
            nota = ZN[ds].get(n, -np.inf) >= ZD
            n_def += av
            n_any += av or nota
            if av and not nota:
                top = Counter(max(z, key=z.get) for z in x.z if z and max(z.values()) >= K).most_common(1)
                rec.append(f"{ds} {n} ({top[0][0] if top else '?'}, z {np.median(x.zmax):.1f})")
    n_tot = DF[DF.defecto != "bueno"].groupby(["dataset", "defecto"]).ngroups
    w(f"| {K:g} | {n_goods}/{len(goods)} | {n_def}/{n_tot} | {n_any}/{n_tot} | {len(rec)} |")
    detail[K] = rec

for K in KS:
    w(f"\n### K = {K:g}\n")
    w("Recovered (no score sees them, the warning does): " + ("; ".join(detail[K]) or "none") + ".\n")
    goods = DF[(DF.defecto == "bueno") & (DF.zmax >= K)]
    if len(goods):
        w("Warned clean tables:\n")
        for r in goods.itertuples():
            fired = sorted(((m, z) for m, z in r.z.items() if z >= K), key=lambda t: -t[1])
            w(f"- {r.dataset} sample {r.muestra}: " + ", ".join(f"{m} ({z:.1f})" for m, z in fired))

w("\n## z of the warning on the clean tables (maximum per table)\n")
w("| dataset | " + " | ".join(f"m{k}" for k in sorted(DF.muestra.unique())) + " |")
w("|---|" + "---|" * DF.muestra.nunique())
for ds in DATASETS:
    g = DF[(DF.dataset == ds) & (DF.defecto == "bueno")].set_index("muestra").zmax
    w(f"| {ds} | " + " | ".join(f"{g.get(k, float('nan')):.1f}" for k in sorted(DF.muestra.unique())) + " |")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("written", OUT)
