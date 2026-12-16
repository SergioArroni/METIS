"""Evaluates the bank of known defects with one validator.

Usage: evaluate_bank.py <metis|sdmetrics|syntheval|synthcity> <cases_dir>/<dataset> <out.jsonl> [k_from k_to]

SEED_OFFSET=<n> adds n to the evaluation seed of every validator: the same cases, another seed
(the extra seeds 1000 and 2000 of the paper).

Each validator scores each case with the scores it publishes itself, without rescaling them:

  metis      fidelity, utility, privacy and composite (holdout H, target of the table)
  sdmetrics  quality (QualityReport: Column Shapes + Column Pair Trends, the SDV score) and
             dcr_overfitting (DCROverfittingProtection, with H as validation data)
  syntheval  full_eval preset (fast_eval with a continuous target): mean of n_val per dimension
             (utility, privacy) and over all metrics
  synthcity  see the corresponding branch

Resumable: each case is appended to the output as soon as it finishes.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
VAL, CASES, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
meta = json.load(open(CASES / "meta.json"))
K_FROM = int(sys.argv[4]) if len(sys.argv) > 4 else 0
TASK = meta.get("task_type", "classification")
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", "0"))
K_TO = int(sys.argv[5]) if len(sys.argv) > 5 else meta["n_good"]
target, cat_cols = meta["target"], meta["cat_cols"]
# Identifiers do not describe the population: METIS excludes them and the other validators must not see them.
IDS = [c for c, s in meta["schema"].items() if (s if isinstance(s, str) else s.get("type")) == "id"]
schema = {c: s for c, s in meta["schema"].items() if c not in IDS}


def load(name):
    if VAL == "synthcity":
        return pd.read_csv(CASES / f"{name}.csv.gz", dtype={c: str for c in cat_cols},
                           keep_default_na=False, na_values={c: [""] for c in schema if c not in cat_cols})
    return pd.read_pickle(CASES / f"{name}.pkl").drop(columns=IDS)


A, H = load("A"), load("H")


def clean(df):
    """Explicit types for the validators that infer them: numerical columns to float, categorical ones to str."""
    out = df.copy()
    for c in out.columns:
        if c in cat_cols:
            out[c] = out[c].astype(str)
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    return out


if VAL == "metis":
    from metis.interface.sdk import Evaluator

    ev = Evaluator()
    conf = {"data": {"schema": schema, "target": target, "task_type": TASK},
            "metrics": ["fidelity", "utility", "privacy"], "evaluation": {"n_runs": 1}}

    def score(synth, k):
        s = ev.evaluate(A, synth, conf, seed=k + SEED_OFFSET, holdout=H)
        a = s.aggregates
        return {"fidelity": a.get("fidelity_score"), "utility": a.get("utility_score"),
                "privacy": a.get("privacy_score"), "composite": a.get("composite_score")}

elif VAL == "sdmetrics":
    from sdmetrics.reports.single_table import DiagnosticReport, QualityReport
    from sdmetrics.single_table import DCROverfittingProtection

    md = {"columns": {c: {"sdtype": "categorical" if c in cat_cols else "numerical"} for c in A.columns}}
    A_c, H_c = clean(A), clean(H)

    def score(synth, k):
        s = clean(synth)
        rep = QualityReport()
        rep.generate(A_c, s, md, verbose=False)
        props = rep.get_properties().set_index("Property")["Score"].to_dict()
        dcr = DCROverfittingProtection.compute(real_training_data=A_c, synthetic_data=s,
                                               real_validation_data=H_c, metadata={"tables": {"t": md}},
                                               table_name="t")
        diag = DiagnosticReport()
        diag.generate(A_c, s, md, verbose=False)
        dprops = diag.get_properties().set_index("Property")["Score"].to_dict()
        return {"quality": rep.get_score(), "column_shapes": props.get("Column Shapes"),
                "column_pair_trends": props.get("Column Pair Trends"), "dcr_overfitting": dcr,
                "diagnostic": diag.get_score(), "data_validity": dprops.get("Data Validity")}

elif VAL == "syntheval":
    from syntheval import SynthEval

    A_c, H_c = clean(A), clean(H)
    se = SynthEval(A_c, holdout_dataframe=H_c, cat_cols=cat_cols, verbose=False, enable_plots=False,
                   console="off", missing_directive="drop", show_warnings=False)

    def score(synth, k):
        np.random.seed(k + SEED_OFFSET)
        res = se.evaluate(clean(synth), analysis_target=target, presets_file="full_eval" if TASK == "classification" else "fast_eval")
        res = res[np.isfinite(pd.to_numeric(res["n_val"], errors="coerce"))]
        out = {f"m:{r.metric}": float(r.n_val) for r in res.itertuples()}
        for dim, g in res.groupby("dim"):
            out[dim] = float(g["n_val"].astype(float).mean())
        out["all"] = float(res["n_val"].astype(float).mean())
        return out

elif VAL == "synthcity":
    # synthcity publishes no aggregate score: each metric comes with its direction (maximize/minimize).
    # Each metric is stored and, as with SynthEval, the mean per category and overall of those in
    # [0, 1], oriented so that higher is better (1 - v if the direction is minimize).
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from synthcity.metrics import Metrics
    from synthcity.plugins.core.dataloader import GenericDataLoader

    SC_METRICS = {
        "sanity": ["data_mismatch", "common_rows_proportion", "nearest_syn_neighbor_distance",
                   "close_values_probability", "distant_values_probability"],
        "stats": ["jensenshannon_dist", "chi_squared_test", "feature_corr", "inv_kl_divergence", "ks_test",
                  "max_mean_discrepancy", "wasserstein_dist", "prdc", "alpha_precision"],
        "performance": ["xgb"],
        "detection": ["detection_xgb"],
        "privacy": ["delta-presence", "k-anonymization", "k-map", "distinct l-diversity", "identifiability_score"],
    }

    def _num(df):
        # categorical columns as text: synthcity encodes them itself; numerical missing values to the median
        out = clean(df)
        return out.fillna(out.median(numeric_only=True))

    A_n = _num(A)
    X_gt = GenericDataLoader(A_n, target_column=target)

    def score(synth, k):
        s = _num(synth)
        X_syn = GenericDataLoader(s, target_column=target)
        res = Metrics.evaluate(X_gt, X_syn, metrics=SC_METRICS, task_type=TASK,
                               random_state=k + SEED_OFFSET, use_cache=False)
        out, by_cat = {}, {}
        for name, row in res.iterrows():
            v = float(row["mean"])
            if not np.isfinite(v):
                continue
            out[f"m:{name}"] = v
            if 0.0 <= v <= 1.0:
                o = v if row["direction"] == "maximize" else 1.0 - v
                by_cat.setdefault(name.split(".")[0], []).append(o)
        for cat, vals in by_cat.items():
            out[cat] = float(np.mean(vals))
        allv = [x for vals in by_cat.values() for x in vals]
        out["all"] = float(np.mean(allv)) if allv else float("nan")
        return out

else:
    raise SystemExit(f"unknown validator: {VAL}")

done = set()
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["dataset"] == meta["dataset"]:
            done.add((r["muestra"], r["defecto"]))

for k in range(K_FROM, K_TO):
    for name in meta["family"]:
        if (k, name) in done:
            continue
        t0 = time.perf_counter()
        try:
            rec = score(load(f"k{k}__{name}"), k)
            err = None
        except Exception as exc:  # noqa: BLE001
            rec, err = {}, f"{type(exc).__name__}: {exc}"[:300]
        rec.update({"validador": VAL, "dataset": meta["dataset"], "muestra": k, "defecto": name,
                    "familia_defecto": meta["family"][name], "error": err,
                    "segundos": round(time.perf_counter() - t0, 1)})
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
    print(VAL, meta["dataset"], "sample", k, "done", flush=True)
