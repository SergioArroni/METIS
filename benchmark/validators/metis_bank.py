"""METIS on the bank of known defects, configured as in the generator benchmark.

Usage: metis_bank.py <cases_dir>/<dataset> <output.jsonl> [k_from k_to]

- Configuration: the one of the dataset (metis/configs/config_<ds>.yaml of the package: metrics,
  calibration) with the schema of the bank (a dataset of the study of the types may name another base in
  meta.json, config_base).  It is written to
  $METIS_BENCH_WORK/metis/conf (default ./bench_work) because the calibration cache identifies it by
  the file.
- Calibration: as in the orchestrator of the benchmark (sota_models/comparison/orchestrator.py), once
  on the full real table (full.pkl: A, H and B), whose thirds have the size of what is evaluated, and
  every evaluation points to those bounds with calibration.bounds_file.
- Utility: the signal is measured once per table (Evaluator.measure_utility_signal on A and H).
- The scores per dimension (calibrated and raw), the metrics excluded by the calibration and the rules
  axis (rate of synthetic rows that break some rule) are saved.

Environment switches: FLAT=1 (METIS without types), SCHEMA_LEVEL=0|2|inf (simpler schemas, or the one
METIS infers), EXTRA_UTILITY=1 (privacy and utility bank), described below, and SEED_OFFSET=<n> (the
same cases evaluated with seed k + n, for the extra seeds 1000 and 2000 of the paper).
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
import yaml

import metis
from metis.calibrate.cache.cache_manager import CacheManager
from metis.calibrate.cache.fingerprint import (
    compute_config_fingerprint,
    compute_data_fingerprint,
    generate_cache_key,
)
from metis.interface.sdk import Evaluator

warnings.filterwarnings("ignore")
CASES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.load(open(CASES / "meta.json"))
DS = meta["dataset"]
K_FROM = int(sys.argv[3]) if len(sys.argv) > 3 else 0
K_TO = int(sys.argv[4]) if len(sys.argv) > 4 else meta["n_good"]
CONFIGS = Path(metis.__file__).resolve().parent / "configs"
WORK = Path(os.environ.get("METIS_BENCH_WORK", "bench_work"))
# EXTRA_UTILITY=1: privacy and utility bank, with TTS, TRTS and TTRS added to the evaluation and its own
# configuration files and calibration cache.
EXTRA_UTILITY = os.environ.get("EXTRA_UTILITY") == "1"
# SCHEMA_LEVEL: the ladder of the type schema (Section 5), whose level 1 is FLAT=1 and level 3 the declared
# schema.  0: only the format of each column (numeric if it comes as a number, nominal otherwise, without
# excluding identifiers); 2: the declared schema with ordinal columns as nominal; inf: the schema that
# METIS infers from A.
SCHEMA_LEVEL = os.environ.get("SCHEMA_LEVEL")

base = yaml.safe_load(open(CONFIGS / f"config_{meta.get('config_base') or DS}.yaml", encoding="utf-8"))
config = {k: base[k] for k in ("data", "metrics", "reproducibility", "calibration", "evaluation") if k in base}
schema = meta["schema"]
# Ablation without types (FLAT=1): no rich types, like a tool that only tells numeric from categorical:
# ordinal to nominal and discrete to continuous (no levels, step or rules derived from them).
FLAT = os.environ.get("FLAT") == "1"
if FLAT:
    def _flat(s):
        t = s if isinstance(s, str) else s.get("type")
        return {"ordinal": "nominal", "discrete": "continuous"}.get(t, s)

    schema = {c: _flat(s) for c, s in schema.items()}
TAG = f"{DS}_plano" if FLAT else DS
if SCHEMA_LEVEL == "2":
    schema = {c: ("nominal" if (s if isinstance(s, str) else s.get("type")) == "ordinal" else s)
              for c, s in meta["schema"].items()}
    TAG = f"{DS}_n2"
elif SCHEMA_LEVEL == "0":
    _A0 = pd.read_pickle(CASES / "A.pkl")
    schema = {c: ("continuous" if pd.api.types.is_numeric_dtype(_A0[c]) and not pd.api.types.is_bool_dtype(_A0[c])
                  else "nominal") for c in _A0.columns}
    TAG = f"{DS}_n0"
elif SCHEMA_LEVEL == "inf":
    from metis.infrastructure.typing import infer_schema

    schema = dict(infer_schema(pd.read_pickle(CASES / "A.pkl")).schema)
    TAG = f"{DS}_ninf"
    print(DS, "inferred schema", schema, flush=True)
CACHE_NAME = f"{'banco4' if EXTRA_UTILITY else 'banco3'}_{TAG}"
config["data"] = {"schema": schema, "target": meta["target"], "task_type": meta.get("task_type", "classification")}
config["evaluation"] = {"n_runs": 1}
_nA, _nF = len(pd.read_pickle(CASES / "A.pkl")), len(pd.read_pickle(CASES / "full.pkl"))
config["calibration"] = {**(config.get("calibration") or {}), "split": [1 / 3, 1 / 3, 1 / 3],
                         "sample_percentage": 100.0 * (_nA + 0.5) / _nF}
conf_dir = WORK / "metis" / ("conf4" if EXTRA_UTILITY else "conf")
conf_dir.mkdir(parents=True, exist_ok=True)
conf_path = conf_dir / f"config_{TAG}.yaml"
# Several processes of the same dataset (one per sample) share the file: it is only written when it changes,
# so that none reads a half-written file (the calibration cache identifies it by its content).
conf_text = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
if not conf_path.exists() or conf_path.read_text(encoding="utf-8") != conf_text:
    conf_path.write_text(conf_text, encoding="utf-8")

full = pd.read_pickle(CASES / "full.pkl")
A, H = pd.read_pickle(CASES / "A.pkl"), pd.read_pickle(CASES / "H.pkl")
cal = config["calibration"]
n_it, pct, seed0 = cal.get("n_iterations", 10), cal.get("sample_percentage", 100.0), cal.get("base_seed", 42)
t0 = time.perf_counter()
CacheManager(dataset_name=CACHE_NAME).get_or_calibrate(
    real_data=full, config_path=str(conf_path), n_iterations=n_it, sample_percentage=pct, base_seed=seed0,
    n_jobs=cal.get("n_jobs", 1), tune_aggregators=cal.get("tune_aggregators", True))
key = generate_cache_key(data_fingerprint=compute_data_fingerprint(full),
                         config_fingerprint=compute_config_fingerprint(str(conf_path)), n_iterations=n_it,
                         sample_size=int(len(full) * pct / 100.0), base_seed=seed0)
bounds = CacheManager(dataset_name=CACHE_NAME).find_cache_path(key)
assert bounds, "the calibration just made is not found"
config["calibration"] = {**cal, "bounds_file": str(bounds)}
if EXTRA_UTILITY:
    config["metrics"] = list(config["metrics"]) + ["utility.tts", "utility.trts", "utility.ttrs"]
print(DS, "calibration", bounds.name, round(time.perf_counter() - t0), "s", flush=True)

ev = Evaluator()
signal = ev.measure_utility_signal(A, config, holdout=H)
print(DS, "utility signal", {k: v for k, v in (signal or {}).items() if not isinstance(v, (list, dict))}, flush=True)

def jerarquia(h):
    """Score of each category and subcategory: "dimension.category[.subcategory]" -> score."""
    out = {}
    for fam, fnode in h.items():
        for cat, cnode in ((fnode or {}).get("categories") or {}).items():
            out[f"{fam}.{cat}"] = cnode.get("score")
            for sub, snode in (cnode.get("subcategories") or {}).items():
                out[f"{fam}.{cat}.{sub}"] = snode.get("score")
    return out


done = set()
if OUT.exists():
    for line in OUT.read_text().splitlines():
        r = json.loads(line)
        if r["dataset"] == DS:
            done.add((r["muestra"], r["defecto"]))

for k in range(K_FROM, K_TO):
    for name, fam in meta["family"].items():
        if (k, name) in done:
            continue
        t0 = time.perf_counter()
        try:
            s = ev.evaluate(A, pd.read_pickle(CASES / f"k{k}__{name}.pkl"), config, seed=k + int(os.environ.get("SEED_OFFSET", "0")), holdout=H,
                            utility_signal=signal)
            a, c = s.aggregates, s.artifacts.get("constraints") or {}
            rec = {f: a.get(f"{f}_score") for f in ("fidelity", "utility", "privacy")}
            rec.update({f"{f}_raw": a.get(f"{f}_score_raw") for f in ("fidelity", "utility", "privacy")})
            rec.update({"composite": a.get("composite_score"), "calibrated": a.get("composite_score_calibrated"),
                        "n_excluded": len(a.get("calibration_excluded") or []),
                        "validez": None if not c else 1.0 - (c.get("synthetic_rows_violating_any_rate") or 0.0),
                        "reglas_fallidas": c.get("n_failed"), "reglas": c.get("n_rules"),
                        "metricas": {r.id: (r.value if r.value == r.value else None) for r in s.results},
                        "jerarquia": jerarquia(a.get("hierarchy") or {})})
            err = None
        except Exception as exc:  # noqa: BLE001
            rec, err = {}, f"{type(exc).__name__}: {exc}"[:300]
        rec.update({"validador": "metis_plano" if FLAT else "metis", "dataset": DS, "muestra": k, "defecto": name, "familia_defecto": fam,
                    "error": err, "segundos": round(time.perf_counter() - t0, 1)})
        with OUT.open("a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
    print("metis", DS, "sample", k, "done", flush=True)
