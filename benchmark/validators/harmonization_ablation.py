"""Ablation of the harmonization (Section 4.1 of the paper) on the bank of known defects, without evaluating again.

Usage: harmonization_ablation.py <res/metis.jsonl> <cache_dir> <out.md>

Variants of the harmonization of the fidelity metrics (privacy and utility are not harmonized):
  metis         the one of METIS: one transformation per family (N1 1 − d, N2 exp(−d/s), N3 similarity, N4 1/(1 + |d|))
  inversa       1/(1 + d) for every discrepancy
  exponencial   exp(−d) for all of them (s = 1)
  lineal        max(0, 1 − d) for all of them
  s*k           N2 with its scale s multiplied by k (k = 0.25, 0.5, 2, 4)
The discrepancy d is recovered by inverting the harmonization of METIS; the iterations of the calibration go
through the same transformation, and the anchors and exclusions are computed again.  The report gives the
detections of the bank (z >= 3, median over 5 samples), the flagged clean tables and the Spearman ρ between
the composite and the one of METIS.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import reaggregate as ra

RES, CACHE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
recs = ra.load_records([RES])
DATASETS = sorted({r["dataset"] for r in recs})
BOUNDS = {ds: ra.load_bounds(CACHE, ds) for ds in DATASETS}
FAM = {(r["dataset"], r["defecto"]): r.get("familia_defecto") for r in recs if r["defecto"] != "bueno"}
VARIANTS = ["metis", "inversa", "exponencial", "lineal", "s*0.25", "s*0.5", "s*2", "s*4"]


def run(variant):
    fn = ra.harmonize(variant)
    nb = {ds: ra.rebound(BOUNDS[ds], fn) for ds in DATASETS}
    rows = []
    for r in recs:
        a = ra.aggregate(r, nb[r["dataset"]], fn)
        rows.append({**{k: r[k] for k in ra.KEY}, **{k: a[k] for k in ra.NOTES}, "stored": r.get("composite")})
    return pd.DataFrame(rows)


L = [__doc__.split("Usage:")[0].strip(), ""]
w = L.append
res = {v: run(v) for v in VARIANTS}
base = res["metis"]
err = float(np.nanmax(np.abs(base.composite.astype(float) - base.stored.astype(float))))
w(f"Check: the re-aggregation of METIS reproduces the stored composite with a maximum error of {err:.2e}.\n")
w(f"Families of the defects: {sorted(set(FAM.values()), key=str)}\n")
w("| variant | overall | any | fidelity (fidelity score) | utility | privacy | validity | flagged clean | ρ with METIS (min. per dataset) |")
w("|---|---|---|---|---|---|---|---|---|")
for v in VARIANTS:
    d = res[v]
    c = ra.counts(d, FAM)
    rho = min(spearmanr(d[d.dataset == ds].composite, base[base.dataset == ds].composite)[0] for ds in DATASETS)
    w(f"| {v} | {c['general']}/{c['n']} | {c['alguna']}/{c['n']} | {c['fid_fidelidad']}/{c['n_fid']} | "
      f"{c['utility_general']}/{c['utility_alguna']} | {c['privacy_general']}/{c['privacy_alguna']} | "
      f"{c['validez_general']}/{c['validez_alguna']} | {c['fp']}/{c['n_buenas']} | {rho:.3f} |")
w("\nUtility, privacy and validity: overall / any.\n")

w("## Defects whose state changes against METIS (overall score)\n")
zb = ra.z_table(base, "composite")
for v in VARIANTS[1:]:
    zv = ra.z_table(res[v], "composite")
    gan = sorted(k for k in zb if zb[k] < ra.ZD <= zv.get(k, -np.inf))
    pierde = sorted(k for k in zb if zv.get(k, -np.inf) < ra.ZD <= zb[k])
    f = lambda ks: "; ".join(f"{a} {b}" for a, b in ks) or "—"
    w(f"- **{v}**: gains {len(gan)} ({f(gan)}); loses {len(pierde)} ({f(pierde)})")

w("\n## Noise of the clean tables: mean ± sd of the composite\n")
w("| variant | " + " | ".join(DATASETS) + " |")
w("|---|" + "---|" * len(DATASETS))
for v in VARIANTS:
    d = res[v]
    cells = [f"{d[(d.dataset == ds) & (d.defecto == 'bueno')].composite.mean():.3f} ± "
             f"{d[(d.dataset == ds) & (d.defecto == 'bueno')].composite.std(ddof=1):.3f}" for ds in DATASETS]
    w(f"| {v} | " + " | ".join(cells) + " |")
open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("written", OUT)
