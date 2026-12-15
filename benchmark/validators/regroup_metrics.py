"""Does the score improve if each subcategory groups metrics that measure the same thing?  Re-aggregates the
bank with alternative fidelity taxonomies (same values of each metric and same calibrations).

Usage: regroup_metrics.py <res/metis.jsonl> <res_estudio/metis_est_*.jsonl glob> <cache_dir> <out.md>

  actual     the earlier taxonomy of METIS, before this regrouping
  propuesta  global = {mmd, energy_distance}; missingness in a category of its own; outliers_coverage to
             tails; correlation_matrix to num–num; scales split into location {delta_mean,
             delta_median, cohens_d} and dispersion {delta_iqr, delta_mad}
  sin_ausentes_aparte   the proposal with missingness inside global
  global_A   global with subcategories distances {mmd, energy_distance} and missingness {missingness};
             correlation_matrix to num–num, outliers_coverage to tails; scales split (four categories)
  global_B   the five metrics of global in four subcategories (distances, structure, coverage, missingness),
             without moving metrics to other categories; scales split
  ausentes_en_marginal  the proposal with missingness as a subcategory of marginal (four categories)
  solo_global           the proposal in global, with scales as they were
  A, G2, G3, T*         the installed taxonomy and variants of it (see variant())
For each variant: detections of the bank (128), flagged clean tables, diluted defects (some metric with
z >= 3 and no score) over the bank and the study, and the coherence of each group (internal Spearman ρ
against external, median over datasets).
"""

from __future__ import annotations

import copy
import glob
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import reaggregate as ra
from metis.domain import taxonomy as tx

RES, EST, CACHE, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
recs = ra.load_records([RES] + sorted(glob.glob(EST)))
bank = {(r["dataset"], r["defecto"]) for r in ra.load_records([RES])}
DATASETS = sorted({r["dataset"] for r in recs})
BOUNDS = {ds: ra.load_bounds(CACHE, ds) for ds in DATASETS}
FAM = {(r["dataset"], r["defecto"]): r.get("familia_defecto") for r in recs
       if r["defecto"] != "bueno" and (r["dataset"], r["defecto"]) in bank}
INSTALADA = copy.deepcopy(tx.FIDELITY_METRICS)
_f = lambda *ms: [f"fidelity.{m}" for m in ms]
ACTUAL = {  # METIS before the regrouping
    "global": {"description": "", "metrics": _f("correlation_matrix", "mmd", "energy_distance", "outliers_coverage", "missingness")},
    "detection": {"description": "", "metrics": _f("discriminator")},
    "marginal": {"description": "", "subcategories": {
        "tails": _f("ks", "wasserstein", "anderson_darling", "hellinger", "kde_ise", "delta_exceedance"),
        "scales": _f("delta_mean", "delta_median", "delta_iqr", "delta_mad", "cohens_d"),
        "coverage": _f("tvd", "js", "kl", "psi", "entropy_delta", "gini_delta")}},
    "conditional": {"description": "", "subcategories": {
        "num_num": _f("pearson", "spearman", "dcor", "mi"),
        "num_cat": _f("eta_squared", "point_biserial", "kruskal_epsilon"),
        "cat_cat": _f("cramers_v", "theils_u", "chi2_stat")}},
}
M = ACTUAL["marginal"]["subcategories"]
C = ACTUAL["conditional"]["subcategories"]


def variant(name):
    if name.startswith(("T", "G")):
        f = copy.deepcopy(INSTALADA)
        subs = f["marginal"]["subcategories"]
        loc, disp = subs.pop("location"), subs.pop("dispersion")
        f["marginal"]["subcategories"] = {"tails": subs["tails"], "scales": loc + disp, "coverage": subs["coverage"]}
        del f["detection"]
        D, M, Dis = ["fidelity.mmd", "fidelity.energy_distance"], ["fidelity.missingness"], ["fidelity.discriminator"]
        if name == "T1":    # global: distances, detection, missingness
            f["global"] = {"description": "", "subcategories": {"distances": D, "detection": Dis, "missingness": M}}
        elif name == "T2":  # global: distances, detection; missingness as a subcategory of marginal
            f["global"] = {"description": "", "subcategories": {"distances": D, "detection": Dis}}
            f["marginal"]["subcategories"]["missingness"] = M
        elif name == "T3":  # global: multivariate {mmd, energy, discriminator} and missingness
            f["global"] = {"description": "", "subcategories": {"multivariate": D + Dis, "missingness": M}}
        elif name == "T4":  # global: detection alone; distances and missingness as subcategories of marginal
            f["global"] = {"description": "", "metrics": Dis}
            f["marginal"]["subcategories"]["distances"] = D
            f["marginal"]["subcategories"]["missingness"] = M
        elif name in ("G2", "G3"):  # global: distances and detection; G2 missingness in marginal, G3 without missingness
            f["global"] = {"description": "", "subcategories": {"distances": D, "detection": Dis}}
            if name == "G2":
                f["marginal"]["subcategories"]["missingness"] = M
        elif name in ("T1w2", "T1w3"):
            f["global"] = {"description": "", "subcategories": {"distances": D, "detection": Dis, "missingness": M}}
        elif name == "T8":  # global: detection and missingness; distances as a subcategory of marginal
            f["global"] = {"description": "", "subcategories": {"detection": Dis, "missingness": M}}
            f["marginal"]["subcategories"]["distances"] = D
        elif name == "T5":  # global without subcategories {mmd, energy, discriminator}; missingness in marginal
            f["global"] = {"description": "", "metrics": D + Dis}
            f["marginal"]["subcategories"]["missingness"] = M
        return f
    if name == "A":
        return copy.deepcopy(INSTALADA)
    if name == "A_deteccion_en_global":
        f = copy.deepcopy(INSTALADA)
        del f["detection"]
        f["global"]["subcategories"]["detection"] = ["fidelity.discriminator"]
        return f
    if name == "A_escalas_juntas":
        f = copy.deepcopy(INSTALADA)
        subs = f["marginal"]["subcategories"]
        loc, disp = subs.pop("location"), subs.pop("dispersion")
        f["marginal"]["subcategories"] = {"tails": subs["tails"], "scales": loc + disp, "coverage": subs["coverage"]}
        return f
    f = copy.deepcopy(ACTUAL)
    if name == "actual":
        return f
    f["global"]["metrics"] = ["fidelity.mmd", "fidelity.energy_distance"]
    f["missingness"] = {"description": "Amount and pattern of missing values", "metrics": ["fidelity.missingness"]}
    f["marginal"]["subcategories"]["tails"] = M["tails"] + ["fidelity.outliers_coverage"]
    f["conditional"]["subcategories"]["num_num"] = C["num_num"] + ["fidelity.correlation_matrix"]
    if name != "solo_global":
        subs = f["marginal"]["subcategories"]
        del subs["scales"]
        subs["location"] = ["fidelity.delta_mean", "fidelity.delta_median", "fidelity.cohens_d"]
        subs["dispersion"] = ["fidelity.delta_iqr", "fidelity.delta_mad"]
    if name == "sin_ausentes_aparte":
        del f["missingness"]
        f["global"]["metrics"].append("fidelity.missingness")
    if name == "global_A":
        del f["missingness"]
        f["global"] = {"description": "", "subcategories": {
            "distances": ["fidelity.mmd", "fidelity.energy_distance"], "missingness": ["fidelity.missingness"]}}
    if name == "global_B":
        del f["missingness"]
        f["marginal"]["subcategories"]["tails"] = M["tails"]
        f["conditional"]["subcategories"]["num_num"] = C["num_num"]
        f["global"] = {"description": "", "subcategories": {
            "distances": ["fidelity.mmd", "fidelity.energy_distance"], "structure": ["fidelity.correlation_matrix"],
            "coverage": ["fidelity.outliers_coverage"], "missingness": ["fidelity.missingness"]}}
    if name == "ausentes_en_marginal":
        del f["missingness"]
        f["marginal"]["subcategories"]["missingness"] = ["fidelity.missingness"]
    return f


# ρ between metrics (all the tables of each dataset, median over datasets)
MDF = pd.DataFrame([{**{k: r[k] for k in ra.KEY}, **(r.get("metricas") or {})} for r in recs])
METRICS = [c for c in MDF.columns if c.startswith(("fidelity.", "privacy.", "utility.")) and MDF[c].notna().any()]
_rho = {}
for ds in DATASETS:
    d = MDF[MDF.dataset == ds]
    for a, b in combinations(METRICS, 2):
        x = d[[a, b]].dropna().astype(float)
        if len(x) > 20 and x[a].nunique() > 2 and x[b].nunique() > 2:
            r = spearmanr(x[a], x[b])[0]
            if np.isfinite(r):
                _rho.setdefault(frozenset((a, b)), []).append(r)
RHO = {k: float(np.median(v)) for k, v in _rho.items() if len(v) >= 2}


def group_of(m):
    h = tx.get_metric_hierarchy(m)
    return ".".join(x for x in (h["family"], h["category"], h.get("subcategory")) if x)


L = [__doc__.split("Usage:")[0].strip(), ""]
w = L.append
summary, groups_txt = [], []
for name in ("A", "G2", "G3"):
    ra.patch_taxonomy(variant(name))
    ra.WEIGHTS = {"fidelity.global.detection": float(name[-1])} if name.startswith("T1w") else None
    rows = []
    for r in recs:
        if name == "G3":
            r = {**r, "metricas": {k: v for k, v in (r.get("metricas") or {}).items() if k != "fidelity.missingness"}}
        a = ra.aggregate(r, BOUNDS[r["dataset"]])
        rows.append({**{k: r[k] for k in ra.KEY}, **{k: a[k] for k in ra.NOTES}, **(r.get("metricas") or {})})
    df = pd.DataFrame(rows)
    dbank = df[[(ds, n) in bank or n == "bueno" for ds, n in zip(df.dataset, df.defecto)]]
    c = ra.counts(dbank, FAM)
    zn = {}
    for col in ra.NOTES:
        for k, z in ra.z_table(df, col).items():
            zn[k] = max(zn.get(k, -np.inf), z)
    zm = {}
    for m in METRICS:
        for k, z in ra.z_table(df, m).items():
            zm[k] = max(zm.get(k, -np.inf), z)
    dil = sorted(k for k in zm if zm[k] >= ra.ZD and zn.get(k, -np.inf) < ra.ZD)
    summary.append((name, c, dil))
    G = {}
    for m in METRICS:
        G.setdefault(group_of(m), []).append(m)
    groups_txt.append(f"\n### {name}\n")
    groups_txt.append("| group | metrics | internal ρ | external ρ |")
    groups_txt.append("|---|---|---|---|")
    for g in sorted(G):
        if not g.startswith("fidelity"):
            continue
        ms = G[g]
        inner = [RHO[frozenset(p)] for p in combinations(ms, 2) if frozenset(p) in RHO]
        outer = [RHO[frozenset((a, o))] for a in ms for o in METRICS if o not in ms and frozenset((a, o)) in RHO]
        f2 = lambda v: f"{np.median(v):.2f}" if v else "—"
        groups_txt.append(f"| {g} | {', '.join(x.split('.', 1)[1] for x in ms)} | {f2(inner)} | {f2(outer)} |")

w("| variant | overall | any | fidelity score (72) | flagged clean | diluted (bank + study) |")
w("|---|---|---|---|---|---|")
for name, c, dil in summary:
    w(f"| {name} | {c['general']}/{c['n']} | {c['alguna']}/{c['n']} | {c['fid_fidelidad']}/{c['n_fid']} | "
      f"{c['fp']}/{c['n_buenas']} | {len(dil)} |")
for name, c, dil in summary:
    w(f"\n- **{name}**, diluted: " + ("; ".join(f"{a} {b}" for a, b in dil) or "—"))
w("\n## Coherence of the fidelity groups")
L += groups_txt
ra.patch_taxonomy(INSTALADA)
open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("written", OUT)
