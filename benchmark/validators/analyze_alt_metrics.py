"""Do the candidate metrics add anything?  Rule fixed before looking at the results:

A candidate is proposed for METIS only if it meets all three:
  1. adds       it detects (z >= 3) some defect, in >= 2 datasets, that METIS does not detect with
                any of its scores (composite, families, validity).  It is told apart whether no individual
                metric of METIS detects it either (new signal) or some does (the signal is already
                there and is lost when aggregating: that calls for revising the aggregation, not adding a metric).
  2. not redundant  Spearman |rho| < 0.9 with every current metric of METIS (median over
                datasets, over all the cases of the bank).
  3. no noise   no clean table flagged as a defect when compared with the other four (z >= 3).

Usage: analyze_alt_metrics.py <res_dir> <res_estudio_dir> <out.md>
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RES2, REST, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SD_FLOOR, ZD = 0.005, 3.0
KEY = ["dataset", "muestra", "defecto"]


def read(pattern):
    rows = []
    for f in sorted(glob.glob(str(pattern))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error"):
                rows.append(r)
    return rows


met = []
for r in read(RES2 / "metis.jsonl") + read(REST / "metis_est_*.jsonl"):
    d = {k: r[k] for k in KEY + ["familia_defecto"]}
    d.update({s: r.get(s) for s in ("composite", "fidelity", "utility", "privacy", "validez")})
    d.update({f"m:{k}": v for k, v in (r.get("metricas") or {}).items()})
    met.append(d)
M = pd.DataFrame(met).drop_duplicates(KEY)
N = pd.DataFrame(read(REST / "nuevas_*.jsonl")).drop_duplicates(KEY)
CAND = ["u_multi", "u_auc", "u_logloss", "u_brier", "u_accuracy", "u_f1", "discriminador", "alpha_precision",
        "beta_coverage", "authenticity", "rare_recall", "trios"]
SCORES = ["composite", "fidelity", "utility", "privacy", "validez"]
MCOLS = [c for c in M.columns if c.startswith("m:")]
DF = M.merge(N[KEY + CAND + ["total"]], on=KEY, how="outer")
DATASETS = sorted(DF.dataset.unique())


def z_by_defect(ds, col):
    d = DF[DF.dataset == ds]
    if col not in d or d[col].isna().all():
        return {}
    g = d[d.defecto == "bueno"][col].astype(float).dropna()
    if len(g) < 3:
        return {}
    mu, sd = g.mean(), max(g.std(ddof=1), SD_FLOOR)
    out = {}
    for name, x in d[d.defecto != "bueno"].groupby("defecto"):
        v = x[col].astype(float).dropna()
        if len(v):
            out[name] = float(np.median((mu - v) / sd))
    return out


def max_z(ds, cols):
    out = {}
    for c in cols:
        for name, z in z_by_defect(ds, c).items():
            out[name] = max(out.get(name, -np.inf), z)
    return out


Z_SCORES = {ds: max_z(ds, SCORES) for ds in DATASETS}
Z_METRICS = {ds: max_z(ds, MCOLS) for ds in DATASETS}


def goods_fp(ds, col):
    g = DF[(DF.dataset == ds) & (DF.defecto == "bueno")][col].astype(float).dropna().to_numpy()
    fp = 0
    for i in range(len(g)):
        rest = np.delete(g, i)
        fp += (rest.mean() - g[i]) / max(rest.std(ddof=1), SD_FLOOR) >= ZD
    return int(fp), len(g)


def redundancy(col):
    best = {}
    for ds in DATASETS:
        d = DF[(DF.dataset == ds)].dropna(subset=[col])
        for m in MCOLS:
            x = d[[col, m]].dropna()
            if len(x) > 20 and x[m].nunique() > 2 and x[col].nunique() > 2:
                best.setdefault(m, []).append(abs(spearmanr(x[col], x[m])[0]))
    med = {m: float(np.median(v)) for m, v in best.items() if len(v) >= 2}
    if not med:
        return np.nan, "—"
    m = max(med, key=med.get)
    return med[m], m[2:]


L = []
w = L.append
w("# Study: do the candidate metrics add anything to METIS?\n")
for line in __doc__.split("Usage:")[0].strip().splitlines():
    w("> " + line)
w("")
w("| candidate | detections | new against the scores of METIS | … and against every metric of METIS | "
  "max \\|ρ\\| (metric) | FP clean | s/case | meets the rule? |")
w("|---|---|---|---|---|---|---|---|")
detail = {}
for c in CAND:
    det = new_s = new_m = 0
    new_s_list, new_m_list = {}, {}
    fp = n_g = 0
    for ds in DATASETS:
        zc = z_by_defect(ds, c)
        for name, z in zc.items():
            if z >= ZD:
                det += 1
                if Z_SCORES[ds].get(name, -np.inf) < ZD:
                    new_s_list.setdefault(name, []).append(ds)
                    if Z_METRICS[ds].get(name, -np.inf) < ZD:
                        new_m_list.setdefault(name, []).append(ds)
        f, n = goods_fp(ds, c) if c in DF else (0, 0)
        fp, n_g = fp + f, n_g + n
    rho, which = redundancy(c)
    secs = np.nan
    aporta = any(len(v) >= 2 for v in new_s_list.values())
    nueva = any(len(v) >= 2 for v in new_m_list.values())
    ok = aporta and (rho < 0.9 if np.isfinite(rho) else True) and fp == 0
    verdict = ("yes (new signal)" if ok and nueva else "yes (the signal was there, lost when aggregating)" if ok
               else "no")
    fmt = lambda d: "; ".join(f"{k} ({', '.join(v)})" for k, v in sorted(d.items())) or "—"
    w(f"| {c} | {det} | {fmt(new_s_list)} | {fmt(new_m_list)} | {rho:.2f} ({which}) | {fp}/{n_g} | — | {verdict} |")

TARGETS = {
    "utility": (["u_multi", "u_auc", "u_logloss", "u_brier", "u_accuracy", "u_f1"],
                 ["etiquetas_ruidosas_10", "etiquetas_ruidosas", "etiquetas_ruidosas_50", "objetivo_barajado"]),
    "discriminator": (["discriminador"], ["desplazar_005", "colas_extremas", "trios_rotos", "colapso_modos",
                                          "filas_imposibles", "categorias_raras_perdidas", "ordinal_cerca_20"]),
    "α-precision": (["alpha_precision"], ["filas_imposibles", "ruido_uniforme", "fuera_de_rango"]),
    "β-coverage": (["beta_coverage"], ["colapso_modos", "colas_extremas", "colas_cortadas", "categorias_raras_perdidas"]),
    "authenticity": (["authenticity"], ["copias_1", "copias_5", "copias_10", "casi_copias_25"]),
    "rare categories": (["rare_recall"], ["categorias_raras_perdidas", "categorias_aplanadas"]),
    "triples": (["trios"], ["trios_rotos", "relaciones_rotas", "mitad_rota"]),
}
w("\n## Target defects: z of the candidate against METIS\n")
w("\"METIS scores\" = highest z among composite, families and validity; \"METIS metrics\" = highest z among all its individual metrics.\n")
for title, (cols, defects) in TARGETS.items():
    w(f"\n### {title}\n")
    w("| dataset | defect | " + " | ".join(cols) + " | METIS scores | METIS metrics |")
    w("|---|---|" + "---|" * (len(cols) + 2))
    for ds in DATASETS:
        zc = {c: z_by_defect(ds, c) for c in cols}
        for name in defects:
            if not any(name in zc[c] for c in cols):
                continue
            cells = []
            for c in cols + ["__s", "__m"]:
                z = (Z_SCORES[ds] if c == "__s" else Z_METRICS[ds] if c == "__m" else zc[c]).get(name)
                cells.append("—" if z is None or not np.isfinite(z) else (f"**{z:.1f}**" if z >= ZD else f"{z:.1f}"))
            w(f"| {ds} | {name} | " + " | ".join(cells) + " |")

w("\n## Clean tables: mean ± sd of each candidate\n")
w("| candidate | " + " | ".join(DATASETS) + " |")
w("|---|" + "---|" * len(DATASETS))
for c in CAND:
    cells = []
    for ds in DATASETS:
        g = DF[(DF.dataset == ds) & (DF.defecto == "bueno")][c].astype(float).dropna()
        cells.append(f"{g.mean():.3f} ± {g.std(ddof=1):.3f}" if len(g) > 1 else "—")
    w(f"| {c} | " + " | ".join(cells) + " |")
w(f"\nMean time per case (the five families of candidates together): {DF['total'].astype(float).mean():.1f} s\n")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("written", OUT)
