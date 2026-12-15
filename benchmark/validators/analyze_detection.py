"""Analysis of the bank of known defects (heterogeneity, doses, calibration, localization, validity
rules and ablations): the detection tables of the comparison of validators.

Usage: analyze_detection.py <res_dir> <out.md>

Inputs (in res_dir): metis.jsonl, metis_plano_<ds>.jsonl, sdm2_<ds>.jsonl (SDMetrics with
diagnostic), syntheval.jsonl.

Detection: z = (mean of the 5 clean tables - score of the case) / sd of the clean tables (floor
0.005), median over the 5 samples; detected if z >= 3.  Each validator is measured with:
  general  its overall score (METIS composite, SDMetrics Quality, SynthEval mean of everything)
  family   its score of the dimension of the defect (None if it publishes none)
  any      the maximum z over all the aggregate scores it publishes (the most favourable for each one)
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SD_FLOOR, Z_DET = 0.005, 3.0


def load(pattern, tag=None):
    rows = []
    for f in sorted(glob.glob(str(RES / pattern))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("error"):
                continue
            if tag:
                r["validador"] = tag
            rows.append(r)
    return rows


rows = load("metis.jsonl") + load("metis_plano_*.jsonl") + load("sdm2_*.jsonl", "sdmetrics") + load("syntheval.jsonl")

# Metric ablation: METIS reduced to the metrics that SDMetrics uses (Column Shapes: KS and TVD; Column
# Pair Trends: correlation and contingency) and the flat mean of all its fidelity metrics.
SDM_LIKE = ["fidelity.ks", "fidelity.tvd", "fidelity.pearson", "fidelity.cramers_v"]
extra = []
for r in rows:
    if r["validador"] != "metis":
        continue
    m = r.get("metricas") or {}
    sub = [m[k] for k in SDM_LIKE if m.get(k) is not None]
    fid = [v for k, v in m.items() if k.startswith("fidelity.") and v is not None]
    extra.append({**{k: r[k] for k in ("dataset", "muestra", "defecto", "familia_defecto")},
                  "validador": "metis_sdm_metricas", "composite": np.mean(sub) if sub else np.nan,
                  "fidelity": np.mean(sub) if sub else np.nan})
    extra.append({**{k: r[k] for k in ("dataset", "muestra", "defecto", "familia_defecto")},
                  "validador": "metis_media_plana", "composite": np.mean(fid) if fid else np.nan,
                  "fidelity": np.mean(fid) if fid else np.nan})
rows += extra

# SynthEval by groups of metrics (n_val, 1 = best) for the localization.
SE_GROUPS = {
    "marginal": ["m:ks_tvd_stat", "m:frac_ks_sigs", "m:avg_h_dist"],
    "conditional": ["m:corr_mat_diff", "m:mutual_inf_diff", "m:pca_eigval_diff", "m:pca_eigvec_ang"],
    "global": ["m:avg_pMSE", "m:avg_qMSE", "m:avg_dwm_diff", "m:avg_cio"],
    "utility": ["m:avg_F1_diff", "m:avg_F1_diff_hout", "m:auroc"],
    "privacy": ["m:median_DCR", "m:avg_nndr", "m:priv_loss_nndr", "m:nnaa", "m:priv_loss_nnaa", "m:hit_rate",
                "m:eps_identif_risk", "m:priv_loss_eps", "m:mia_recall", "m:mia_precision"],
}
for r in rows:
    if r["validador"] == "syntheval":
        for g, ms in SE_GROUPS.items():
            v = [r[m] for m in ms if r.get(m) is not None and np.isfinite(r[m])]
            r[f"g:{g}"] = np.mean(v) if v else np.nan
    if r["validador"] in ("metis", "metis_plano"):
        for node, v in (r.get("jerarquia") or {}).items():
            r[f"h:{node}"] = v

df = pd.DataFrame(rows)
df = df.drop(columns=[c for c in ("metricas", "jerarquia") if c in df.columns])
VALS = ["metis", "metis_plano", "metis_sdm_metricas", "metis_media_plana", "sdmetrics", "syntheval"]
MAIN = ["metis", "sdmetrics", "syntheval"]
GENERAL = {"metis": "composite", "metis_plano": "composite", "metis_sdm_metricas": "composite",
           "metis_media_plana": "composite", "sdmetrics": "quality", "syntheval": "all"}
FAMILY = {
    "metis": {"fidelity": "fidelity", "utility": "utility", "privacy": "privacy", "validez": "validez"},
    "sdmetrics": {"fidelity": "quality", "privacy": "dcr_overfitting", "validez": "data_validity"},
    "syntheval": {"fidelity": "u", "utility": "u", "privacy": "p"},
}
FAMILY["metis_plano"] = FAMILY["metis"]
FAMILY["metis_sdm_metricas"] = FAMILY["metis_media_plana"] = {"fidelity": "fidelity"}
ALL_SCORES = {"metis": ["composite", "fidelity", "utility", "privacy", "validez"],
              "metis_plano": ["composite", "fidelity", "utility", "privacy", "validez"],
              "metis_sdm_metricas": ["composite"], "metis_media_plana": ["composite"],
              "sdmetrics": ["quality", "column_shapes", "column_pair_trends", "dcr_overfitting", "diagnostic",
                            "data_validity"],
              "syntheval": ["u", "p", "all"]}


def zscores(val, ds, col):
    """{defect: (median z, median drop)} for one score of one validator on one dataset."""
    d = df[(df.validador == val) & (df.dataset == ds)]
    if col not in d.columns:
        return {}
    good = d[d.defecto == "bueno"][col].astype(float).dropna()
    if len(good) < 3:
        return {}
    mu, sd = good.mean(), max(good.std(ddof=1), SD_FLOOR)
    out = {}
    for name, g in d[d.defecto != "bueno"].groupby("defecto"):
        x = g[col].astype(float).dropna()
        if len(x):
            out[name] = (float(np.median((mu - x) / sd)), float(np.median(mu - x)))
    return out


DATASETS = sorted(df.dataset.unique())
FAM_OF = df.drop_duplicates("defecto").set_index("defecto")["familia_defecto"].to_dict()
Z = {}  # (val, ds, mode) -> {defect: (z, drop)}
for v in VALS:
    for ds in DATASETS:
        Z[(v, ds, "general")] = zscores(v, ds, GENERAL[v])
        fam = {}
        for col in set(FAMILY.get(v, {}).values()):
            zc = zscores(v, ds, col)
            for name, zz in zc.items():
                if FAMILY[v].get(FAM_OF.get(name)) == col:
                    fam[name] = zz
        Z[(v, ds, "family")] = fam
        anyz = {}
        for col in ALL_SCORES[v]:
            for name, zz in zscores(v, ds, col).items():
                if name not in anyz or zz[0] > anyz[name][0]:
                    anyz[name] = zz
        Z[(v, ds, "any")] = anyz

L = []
w = L.append


def fmt(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def det_table(defects, vals, modes=("general", "family", "any")):
    w("| dataset | defect | " + " | ".join(f"{v} {m}" for v in vals for m in modes) + " |")
    w("|---|---|" + "---|" * (len(vals) * len(modes)))
    for ds in DATASETS:
        for name in defects:
            cells = []
            seen = False
            for v in vals:
                for m in modes:
                    zz = Z[(v, ds, m)].get(name)
                    if zz:
                        seen = True
                    cells.append("—" if not zz else (f"**{zz[0]:.1f}**" if zz[0] >= Z_DET else f"{zz[0]:.1f}"))
            if seen:
                w(f"| {ds} | {name} | " + " | ".join(cells) + " |")


def det_count(vals, defects=None, modes=("general", "family", "any")):
    w("| validator | " + " | ".join(modes) + " |")
    w("|---|" + "---|" * len(modes))
    for v in vals:
        cells = []
        for m in modes:
            n = k = 0
            for ds in DATASETS:
                for name, (z, _) in Z[(v, ds, m)].items():
                    if defects is None or name in defects:
                        n += 1
                        k += z >= Z_DET
            cells.append(f"{k}/{n}" if n else "—")
        w(f"| {v} | " + " | ".join(cells) + " |")


ALL_DEFECTS = sorted(d for d in df.defecto.unique() if d != "bueno")
w("# Bank of known defects: comparison of validators\n")
w(f"z = (mean of the 5 clean tables − score) / sd of the clean tables (floor {SD_FLOOR}); median of 5 samples; "
  f"**bold** = detected (z ≥ {Z_DET:g}). \"any\" = the largest z over all the aggregate scores the validator publishes.\n")

w("## 0. Noise of the clean tables (mean ± sd of the overall score)\n")
w("| validator | " + " | ".join(DATASETS) + " |")
w("|---|" + "---|" * len(DATASETS))
for v in VALS:
    cells = []
    for ds in DATASETS:
        g = df[(df.validador == v) & (df.dataset == ds) & (df.defecto == "bueno")][GENERAL[v]].astype(float)
        cells.append(f"{g.mean():.3f} ± {g.std(ddof=1):.3f}" if len(g) else "—")
    w(f"| {v} | " + " | ".join(cells) + " |")

w("\n## 1. Count of detections (dataset × defect cases detected / evaluated)\n")
w("### All defects\n")
det_count(VALS)
for fam in ("fidelity", "utility", "privacy", "validez"):
    names = {d for d in ALL_DEFECTS if FAM_OF.get(d) == fam}
    w(f"\n### Family {fam}\n")
    det_count(VALS, names)

w("\n## 2. Detail per defect (main validators)\n")
det_table(ALL_DEFECTS, MAIN)

# Heterogeneity ------------------------------------------------------------------------------
w("\n## 3. Heterogeneity\n")
w("### 3a. Ordinal distance: same mass moved (20 %), neighbouring level against a distant one\n")
w("Median drop of the score (overall and fidelity) and far/near ratio. Without order, the ratio should be around 1.\n")
w("| dataset | validator | score | near drop | far drop | far/near | near z | far z |")
w("|---|---|---|---|---|---|---|---|")
for ds in DATASETS:
    for v in VALS:
        for m in ("general", "family"):
            c, f = Z[(v, ds, m)].get("ordinal_cerca_20"), Z[(v, ds, m)].get("ordinal_lejos_20")
            if c and f:
                ratio = f[1] / c[1] if abs(c[1]) > 1e-9 else np.nan
                w(f"| {ds} | {v} | {m} | {c[1]:.4f} | {f[1]:.4f} | {fmt(ratio, 2)} | {c[0]:.1f} | {f[0]:.1f} |")
w("\n### 3b. Relations broken by type, and ordinals\n")
HET = ["num_cat_rota", "num_num_rota", "cat_cat_rota", "relaciones_rotas", "ordinal_orden_roto", "ordinal_desplazada",
       "ordinal_cerca_20", "ordinal_lejos_20"]
det_table(HET, MAIN)
w("\n### 3c. Validity rules (METIS: rules of the declared schema; SDMetrics: Data Validity inferred from the real table)\n")
VALID = ["discreta_fuera_reticula", "nivel_inventado", "fuera_de_rango"]
det_table(VALID, ["metis", "sdmetrics"], ("family",))
w("\nMean value of the validity score (1 = no violations):\n")
w("| dataset | defect | METIS validity | SDMetrics data_validity |")
w("|---|---|---|---|")
for ds in DATASETS:
    for name in ["bueno"] + VALID:
        a = df[(df.validador == "metis") & (df.dataset == ds) & (df.defecto == name)]
        b = df[(df.validador == "sdmetrics") & (df.dataset == ds) & (df.defecto == name)]
        if len(a) or len(b):
            w(f"| {ds} | {name} | {fmt(a['validez'].astype(float).mean(), 3) if len(a) else '—'} | "
              f"{fmt(b['data_validity'].astype(float).mean(), 3) if len(b) else '—'} |")

w("\n### 3d. Ablation without types (full METIS against METIS with ordinal→nominal and discrete→continuous)\n")
det_table(HET + VALID, ["metis", "metis_plano"], ("general", "family"))
w("\n")
det_count(["metis", "metis_plano"], set(HET + VALID), ("general", "family"))

# Doses --------------------------------------------------------------------------------------
w("\n## 4. Doses\n")
LADDERS = {
    "shift (sd)": [("desplazar_005", 0.05), ("desplazar_010", 0.10), ("desplazar_025", 0.25)],
    "exact copies": [("copias_1", 0.01), ("copias_2", 0.02), ("copias_5", 0.05), ("copias_10", 0.10),
                       ("copias_25", 0.25), ("copias_100", 1.0)],
    "noisy labels": [("etiquetas_ruidosas_10", 0.10), ("etiquetas_ruidosas_50", 0.50)],
}
for title, ladder in LADDERS.items():
    w(f"\n### {title}: z per dose (\"any\" mode); smallest detected dose and monotonicity of the drop\n")
    w("| dataset | validator | " + " | ".join(n for n, _ in ladder) + " | smallest | monotonic |")
    w("|---|---|" + "---|" * (len(ladder) + 2))
    for ds in DATASETS:
        for v in MAIN:
            zz = [Z[(v, ds, "any")].get(n) for n, _ in ladder]
            if not any(zz):
                continue
            mins = [d for (n, d), z in zip(ladder, zz) if z and z[0] >= Z_DET]
            drops = [z[1] for z in zz if z]
            mono = all(b >= a - 1e-9 for a, b in zip(drops, drops[1:]))
            w(f"| {ds} | {v} | " + " | ".join("—" if not z else (f"**{z[0]:.1f}**" if z[0] >= Z_DET else f"{z[0]:.1f}") for z in zz)
              + f" | {mins[0] if mins else 'none'} | {'yes' if mono else 'no'} |")
w("\n### Other doses (single dose)\n")
det_table(["colas_extremas", "categorias_raras_perdidas", "ausentes_mcar"], MAIN)

w("\n### 4b. Metric ablation: METIS with only KS, TVD, Pearson and Cramér (those of SDMetrics) and METIS with the flat mean of its fidelity metrics\n")
fid = {d for d in ALL_DEFECTS if FAM_OF.get(d) == "fidelity"}
det_count(["metis", "metis_sdm_metricas", "metis_media_plana", "sdmetrics"], fid, ("general",))

# Calibration --------------------------------------------------------------------------------
w("\n## 5. Calibration: does a threshold set on one dataset work on the others?\n")
w("Threshold = mean − 3·sd of the clean tables of the source dataset; it is applied to the scores of every other dataset. "
  "FP = fraction of clean tables flagged; TP = fraction of fidelity cases flagged (per case, not per median). "
  "Mean over the 12 source→target pairs.\n")
w("| validator | score | FP | TP | spread across datasets of the mean of the clean tables |")
w("|---|---|---|---|---|")
E3 = [("metis", "fidelity"), ("metis", "fidelity_raw"), ("metis", "composite"), ("metis_plano", "fidelity"),
      ("metis_media_plana", "fidelity"), ("sdmetrics", "quality"), ("syntheval", "u"), ("syntheval", "all")]
for v, col in E3:
    d = df[df.validador == v]
    if col not in d.columns:
        continue
    fps, tps, means = [], [], []
    for s in DATASETS:
        gs = d[(d.dataset == s) & (d.defecto == "bueno")][col].astype(float).dropna()
        if len(gs) < 3:
            continue
        means.append(gs.mean())
        t = gs.mean() - Z_DET * max(gs.std(ddof=1), SD_FLOOR)
        for dd in DATASETS:
            if dd == s:
                continue
            x = d[d.dataset == dd]
            g = x[x.defecto == "bueno"][col].astype(float).dropna()
            b = x[x.familia_defecto == "fidelity"][col].astype(float).dropna()
            if len(g) and len(b):
                fps.append((g < t).mean())
                tps.append((b < t).mean())
    w(f"| {v} | {col} | {fmt(np.mean(fps), 2)} | {fmt(np.mean(tps), 2)} | "
      f"{fmt(np.std(means), 3)} (from {fmt(min(means), 3)} to {fmt(max(means), 3)}) |")

# Localization -------------------------------------------------------------------------------
w("\n## 6. Localization: is the node that drops the most (in z) the expected one?\n")
EXPECT = {}
for n in ["desplazar_numericas", "escala_numericas", "colas_cortadas", "desplazar_005", "desplazar_010", "desplazar_025",
          "colas_extremas", "categorias_aplanadas", "categorias_raras_perdidas", "ruido_uniforme", "ordinal_desplazada",
          "ordinal_cerca_20", "ordinal_lejos_20"]:
    EXPECT[n] = "marginal"
for n in ["relaciones_rotas", "num_cat_rota", "num_num_rota", "cat_cat_rota"]:
    EXPECT[n] = "conditional"
for n in ["copias_1", "copias_2", "copias_5", "copias_10", "copias_25", "copias_100", "casi_copias_25"]:
    EXPECT[n] = "privacy"
for n in ["objetivo_barajado", "etiquetas_ruidosas", "etiquetas_ruidosas_10", "etiquetas_ruidosas_50"]:
    EXPECT[n] = "utility"
SUBEXPECT = {"num_cat_rota": "num_cat", "num_num_rota": "num_num", "cat_cat_rota": "cat_cat"}
NODES = {
    "metis": {"marginal": "h:fidelity.marginal", "conditional": "h:fidelity.conditional", "global": "h:fidelity.global",
              "privacy": "privacy", "utility": "utility"},
    "sdmetrics": {"marginal": "column_shapes", "conditional": "column_pair_trends", "privacy": "dcr_overfitting"},
    "syntheval": {g: f"g:{g}" for g in SE_GROUPS},
}
NODES["metis_plano"] = NODES["metis"]
w("Comparable levels: METIS (marginal, conditional, global, privacy, utility); SDMetrics (Column Shapes, "
  "Column Pair Trends, DCR); SynthEval (its metrics grouped in the same five). Only the cases with "
  "some node at z ≥ 3 are counted; \"possible\" = the expected node exists in that tool.\n")
w("| validator | top-1 hits | cases with detection | possible cases (all) |")
w("|---|---|---|---|")
loc_detail = []
for v, nodes in NODES.items():
    hit = det = poss = 0
    for ds in DATASETS:
        zn = {k: zscores(v, ds, col) for k, col in nodes.items()}
        for name, exp in EXPECT.items():
            if exp not in nodes:
                continue
            zs = {k: zn[k][name][0] for k in nodes if name in zn[k]}
            if not zs:
                continue
            poss += 1
            if max(zs.values()) < Z_DET:
                continue
            det += 1
            top = max(zs, key=zs.get)
            hit += top == exp
            loc_detail.append((v, ds, name, exp, top, zs[top]))
    w(f"| {v} | {hit}/{det} | {det} | {poss} |")
w("\n### Localization failures\n")
w("| validator | dataset | defect | expected | top-1 | top-1 z |")
w("|---|---|---|---|---|---|")
for v, ds, name, exp, top, z in loc_detail:
    if top != exp:
        w(f"| {v} | {ds} | {name} | {exp} | {top} | {z:.1f} |")
w("\n### Dependence subcategory in METIS (num_num / num_cat / cat_cat)\n")
w("| validator | dataset | defect | expected | top-1 | z per subnode |")
w("|---|---|---|---|---|---|")
for v in ("metis", "metis_plano"):
    for ds in DATASETS:
        zn = {s: zscores(v, ds, f"h:fidelity.conditional.{s}") for s in ("num_num", "num_cat", "cat_cat")}
        for name, exp in SUBEXPECT.items():
            zs = {s: zn[s][name][0] for s in zn if name in zn[s]}
            if zs:
                top = max(zs, key=zs.get)
                w(f"| {v} | {ds} | {name} | {exp} | {'**' + top + '**' if top == exp else top} | "
                  + ", ".join(f"{s} {z:.1f}" for s, z in zs.items()) + " |")

w("\n## 7. Is copying rewarded? (copias_100: negative z = the score goes up)\n")
w("| dataset | " + " | ".join(f"{v} general" for v in MAIN) + " |")
w("|---|" + "---|" * len(MAIN))
for ds in DATASETS:
    w(f"| {ds} | " + " | ".join(fmt((Z[(v, ds, 'general')].get('copias_100') or (np.nan,))[0]) for v in MAIN) + " |")

OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("written", OUT, len(L), "lines")
