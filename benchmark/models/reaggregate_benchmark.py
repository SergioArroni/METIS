"""Generator benchmark (Sections 6.1 and 6.2) re-aggregated with the installed taxonomy, without evaluating again.

Usage: reaggregate_benchmark.py <benchmark_results_dir> <benchmark_cache_dir> <output_dir>

The results directory holds the m_*.jsonl files written by evaluate_metis.py and the cache directory its
calibrations.  fidelity.missingness and the optional utility protocols (TTS, TRTS, TTRS) are dropped, so the
score is the one of the configuration of the paper.  Writes to <output_dir>:
  por_semilla.csv     calibrated and raw scores per dataset, generator and seed
  tablas.md           median (IQR) per dataset and generator; Friedman per dataset and dimension; Friedman with
                      the datasets as blocks and the Nemenyi critical difference; ablation of the harmonization
                      (Section 4.1) on the order of the generators
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kendalltau, rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validators"))
import reaggregate as ra  # noqa: E402
from metis.application.aggregator import Aggregator
from metis.calibrate.core.bounds import CalibrationBounds

RES, CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
DROP = {"fidelity.missingness", "utility.tts", "utility.trts", "utility.ttrs"}
DS_ORDER = ["telco", "cardio", "rrhh", "airbnb", "adult"]
GEN_ORDER = ["real_data", "uniform_noise", "bootstrap", "smotenc", "delete_zero", "delete_mean", "bn", "cart",
             "gaussian_copula", "ctgan", "tvae", "dpctgan"]
DIMS = ["fidelity", "utility", "privacy", "composite"]

recs = []
for f in sorted(glob.glob(str(RES / "m_*.jsonl"))):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            r["metricas"] = {k: v for k, v in r["metricas"].items() if k not in DROP}
            recs.append(r)
BOUNDS = {}
for ds in DS_ORDER:
    files = sorted(CACHE.glob(f"bounds_bench2_{ds}_*.json"), key=lambda p: p.stat().st_mtime)
    BOUNDS[ds] = CalibrationBounds.load(str(files[-1]))


def notes(r, bounds, fn=lambda m, v: v):
    a = Aggregator(calibration_bounds=bounds).aggregate(ra._results(r, fn), None)
    return {d: a.get(f"{d}_score") for d in ("fidelity", "utility", "privacy")} | {"composite": a.get("composite_score")}


rows = []
for r in recs:
    cal = notes(r, BOUNDS[r["dataset"]])
    raw = notes(r, None)
    rows.append({"dataset": r["dataset"], "generator": r["generador"], "seed": r["semilla"], **cal,
                 **{f"{k}_raw": v for k, v in raw.items()}})
DF = pd.DataFrame(rows)
DF.to_csv(OUT / "por_semilla.csv", index=False)

L = []
w = L.append
fmt = lambda x: f"{x:.4f}"


def med_iqr(v):
    v = np.asarray(v, float)
    return f"{np.median(v):.4f} ({np.percentile(v, 75) - np.percentile(v, 25):.4f})"


w("## Calibrated median (IQR) per dataset and generator\n")
w("| dataset | generator | fidelity | utility | privacy | composite |")
w("|---|---|---|---|---|---|")
for ds in DS_ORDER:
    for g in GEN_ORDER:
        d = DF[(DF.dataset == ds) & (DF.generator == g)]
        w(f"| {ds} | {g} | " + " | ".join(med_iqr(d[c]) for c in DIMS) + " |")
w("\n## Raw median (IQR) (not calibrated)\n")
w("| dataset | generator | fidelity | utility | privacy |")
w("|---|---|---|---|---|")
for ds in DS_ORDER:
    for g in GEN_ORDER:
        d = DF[(DF.dataset == ds) & (DF.generator == g)]
        w(f"| {ds} | {g} | " + " | ".join(med_iqr(d[c + "_raw"]) for c in ("fidelity", "utility", "privacy")) + " |")

w("\n## Friedman per dataset and dimension (blocks = seeds)\n")
w("| dataset | dimension | χ² | p | W | mean rank of the top three |")
w("|---|---|---|---|---|---|")
for ds in DS_ORDER:
    for c in DIMS:
        piv = DF[DF.dataset == ds].pivot(index="seed", columns="generator", values=c)[GEN_ORDER]
        stat, pv = friedmanchisquare(*[piv[g].to_numpy() for g in GEN_ORDER])
        k, n = piv.shape[1], piv.shape[0]
        W = stat / (n * (k - 1))
        ranks = piv.apply(lambda row: pd.Series(rankdata(-row.to_numpy()), index=row.index), axis=1).mean()
        top = ", ".join(f"{g} {ranks[g]:.1f}" for g in ranks.sort_values().index[:3])
        w(f"| {ds} | {c} | {stat:.1f} | {pv:.2g} | {W:.3f} | {top} |")

w("\n## Friedman with the datasets as blocks (median composite) and Nemenyi\n")
med = DF.groupby(["dataset", "generator"]).composite.median().unstack()[GEN_ORDER].loc[DS_ORDER]
stat, pv = friedmanchisquare(*[med[g].to_numpy() for g in GEN_ORDER])
k, n = len(GEN_ORDER), len(DS_ORDER)
W = stat / (n * (k - 1))
ranks = med.apply(lambda row: pd.Series(rankdata(-row.to_numpy()), index=row.index), axis=1).mean()
cd = 3.268 * np.sqrt(k * (k + 1) / (6 * n))
w(f"χ² = {stat:.2f}, p = {pv:.2g}, W = {W:.3f}; Nemenyi CD (α = 0.05, k = {k}, N = {n}) = {cd:.2f}\n")
w("| generator | mean rank |")
w("|---|---|")
for g in ranks.sort_values().index:
    w(f"| {g} | {ranks[g]:.2f} |")

w("\n## Position of real_data and bootstrap (median composite; 1 = best) and order of the generators\n")
for ds in DS_ORDER:
    order = med.loc[ds].sort_values(ascending=False)
    pos = {g: i + 1 for i, g in enumerate(order.index)}
    w(f"- {ds}: real_data {pos['real_data']}, bootstrap {pos['bootstrap']}; order: " + ", ".join(
        f"{g} {order[g]:.3f}" for g in order.index))

w("\n## Ablation of the harmonization (Section 4.1) on the order of the generators\n")
w("Median composite per generator with each variant; Spearman's ρ and Kendall's τ with the order of METIS, "
  "and whether the first and second generators change (real_data not counted).\n")
w("| variant | " + " | ".join(f"{ds} ρ / τ" for ds in DS_ORDER) + " | changes in the top two |")
w("|---|" + "---|" * (len(DS_ORDER) + 1))
base = None
for v in ["metis", "inversa", "exponencial", "lineal", "s*0.25", "s*0.5", "s*2", "s*4"]:
    fn = ra.harmonize(v)
    nb = {ds: ra.rebound(BOUNDS[ds], fn) for ds in DS_ORDER}
    vr = pd.DataFrame([{"dataset": r["dataset"], "generator": r["generador"], "composite": notes(r, nb[r["dataset"]], fn)["composite"]}
                       for r in recs])
    vm = vr.groupby(["dataset", "generator"]).composite.median().unstack()[GEN_ORDER].loc[DS_ORDER]
    if base is None:
        base = vm
    cells, changes = [], []
    for ds in DS_ORDER:
        rho = spearmanr(vm.loc[ds], base.loc[ds])[0]
        tau = kendalltau(vm.loc[ds], base.loc[ds])[0]
        cells.append(f"{rho:.3f} / {tau:.3f}")
        t_b = [g for g in base.loc[ds].sort_values(ascending=False).index if g != "real_data"][:2]
        t_v = [g for g in vm.loc[ds].sort_values(ascending=False).index if g != "real_data"][:2]
        if t_b != t_v:
            changes.append(f"{ds}: {'/'.join(t_b)} → {'/'.join(t_v)}")
    w(f"| {v} | " + " | ".join(cells) + f" | {'; '.join(changes) or '—'} |")
(OUT / "tablas.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("written", OUT)
