"""Where is the signal lost when aggregating?  METIS on the bank and the defects of the study of alternative metrics.

Usage: analyze_dilution.py <res_dir> <res_estudio_dir> <out.md>

For each dataset and defect, the z of each level of the hierarchy (same criterion as the bank:
z = (mean of the clean tables − value) / max(sd, 0.005), median over the 5 samples):
  metric     the highest z among the individual metrics of METIS
  sub / cat  the highest z among the subcategories and categories (``jerarquia`` of the record)
  family     the highest z among fidelity, utility and privacy (plus validity)
  composite  the z of the composite
A defect "is diluted" if some metric sees it (z ≥ 3) and no score (composite, families, validity)
sees it.  The report says at which level it falls below 3 and which metric saw it.

Also: detection and false positives of the two new metrics (fidelity.discriminator,
utility.log_loss) and of their scores (fidelity.detection, utility.probabilistic).
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES, REST, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SD_FLOOR, ZD = 0.005, 3.0
KEY = ["dataset", "muestra", "defecto"]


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
    d.update({s: r.get(s) for s in ("composite", "fidelity", "utility", "privacy", "validez")})
    d.update({f"m:{k}": v for k, v in (r.get("metricas") or {}).items()})
    d.update({f"h:{k}": v for k, v in (r.get("jerarquia") or {}).items()})
    recs.append(d)
DF = pd.DataFrame(recs).drop_duplicates(KEY)
MCOLS = [c for c in DF.columns if c.startswith("m:")]
SUB = [c for c in DF.columns if c.startswith("h:") and c.count(".") == 2]
CAT = [c for c in DF.columns if c.startswith("h:") and c.count(".") == 1]
FAM = ["fidelity", "utility", "privacy", "validez"]
NOTES = ["composite"] + FAM
DATASETS = sorted(DF.dataset.unique())


def z_of(ds, col):
    d = DF[DF.dataset == ds]
    if col not in d or d[col].isna().all():
        return {}
    g = d[d.defecto == "bueno"][col].astype(float).dropna()
    if len(g) < 3:
        return {}
    mu, sd = g.mean(), max(g.std(ddof=1), SD_FLOOR)
    return {n: float(np.median((mu - x[col].astype(float).dropna()) / sd))
            for n, x in d[d.defecto != "bueno"].groupby("defecto") if x[col].notna().any()}


def best(ds, cols):
    out = {}
    for c in cols:
        for n, z in z_of(ds, c).items():
            if z > out.get(n, (-np.inf, None))[0]:
                out[n] = (z, c)
    return out


def goods_fp(ds, col):
    g = DF[(DF.dataset == ds) & (DF.defecto == "bueno")][col].astype(float).dropna().to_numpy()
    return sum((np.delete(g, i).mean() - g[i]) / max(np.delete(g, i).std(ddof=1), SD_FLOOR) >= ZD
               for i in range(len(g))), len(g)


L = [__doc__.split("Usage:")[0].strip(), ""]
w = L.append
n_det = n_dil = 0
w("## Defects that some metric sees and no score sees\n")
w("| dataset | defect | metric (z) | sub | cat | family | composite |")
w("|---|---|---|---|---|---|---|")
for ds in DATASETS:
    zm, zs, zc, zf = best(ds, MCOLS), best(ds, SUB), best(ds, CAT), best(ds, FAM)
    zcomp = z_of(ds, "composite")
    for n in sorted(zm):
        notes = max([zf.get(n, (-np.inf,))[0], zcomp.get(n, -np.inf)])
        if notes >= ZD:
            n_det += 1
        if zm[n][0] >= ZD and notes < ZD:
            n_dil += 1
            f = lambda t: "—" if t is None else f"{t[0]:.1f} ({t[1][2:] if t[1][:2] in ('m:', 'h:') else t[1]})"
            w(f"| {ds} | {n} | {f(zm[n])} | {f(zs.get(n))} | {f(zc.get(n))} | {f(zf.get(n))} | "
              f"{zcomp.get(n, float('nan')):.1f} |")
w(f"\nDefects seen by some score: {n_det}.  Diluted (a metric sees them, no score does): {n_dil}.\n")

w("## The new metrics and their scores\n")
w("| column | detections (z ≥ 3) | flagged clean |")
w("|---|---|---|")
for col in ("m:fidelity.discriminator", "h:fidelity.detection", "m:utility.log_loss", "h:utility.probabilistic",
            "m:utility.tstr", "fidelity", "utility", "composite"):
    if col not in DF:
        w(f"| {col} | (missing) | |")
        continue
    det = sum(z >= ZD for ds in DATASETS for z in z_of(ds, col).values())
    fp = [goods_fp(ds, col) for ds in DATASETS]
    w(f"| {col} | {det} | {sum(a for a, _ in fp)}/{sum(b for _, b in fp)} |")

w("\n## z per target defect\n")
DIANA = ["trios_rotos", "filas_imposibles", "colapso_modos", "categorias_raras_perdidas", "colas_extremas",
         "etiquetas_ruidosas", "etiquetas_ruidosas_10", "etiquetas_ruidosas_50", "objetivo_barajado"]
COLS = ["m:fidelity.discriminator", "m:utility.log_loss", "m:utility.tstr", "fidelity", "utility", "composite"]
w("| dataset | defect | " + " | ".join(c[2:] if c[:2] == "m:" else c for c in COLS) + " |")
w("|---|---|" + "---|" * len(COLS))
for ds in DATASETS:
    zz = {c: z_of(ds, c) for c in COLS}
    for n in DIANA:
        if any(n in zz[c] for c in COLS):
            cells = [("—" if n not in zz[c] else (f"**{zz[c][n]:.1f}**" if zz[c][n] >= ZD else f"{zz[c][n]:.1f}"))
                     for c in COLS]
            w(f"| {ds} | {n} | " + " | ".join(cells) + " |")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("written", OUT)
