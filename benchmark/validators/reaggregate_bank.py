"""Rewrites records of the bank with the installed taxonomy (three categories, without fidelity.missingness).

Usage: reaggregate_bank.py <cache_dir> <out.jsonl> <in.jsonl> [<in.jsonl> ...]

Same per-metric values and same calibrations (banco3_<ds> or banco3_<ds>_plano depending on the validator
of the record); the scores change (composite, dimensions, hierarchy).  fidelity.missingness is removed from
the metrics, also for the flat mean of the report.
"""
import json
import sys
from pathlib import Path

import reaggregate as ra
from metis.calibrate.core.bounds import CalibrationBounds

CACHE, OUT, INS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
DROP = {"fidelity.missingness"}
_b = {}


def bounds(ds, plano):
    k = (ds, plano)
    if k not in _b:
        pat = f"bounds_banco3_{ds}_plano_calibration_*.json" if plano else f"bounds_banco3_{ds}_calibration_*.json"
        files = [f for f in sorted(CACHE.glob(pat), key=lambda p: p.stat().st_mtime) if plano or "_plano_" not in f.name]
        _b[k] = CalibrationBounds.load(str(files[-1]))
    return _b[k]


OUT.parent.mkdir(parents=True, exist_ok=True)
n = 0
with OUT.open("w") as fh:
    for f in INS:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("error"):
                fh.write(line)
                continue
            r["metricas"] = {k: v for k, v in (r.get("metricas") or {}).items() if k not in DROP}
            a = ra.aggregate(r, bounds(r["dataset"], r.get("validador") == "metis_plano"))
            r.update({k: a[k] for k in ("composite", "fidelity", "utility", "privacy")})
            r["jerarquia"] = a["jerarquia"]
            fh.write(json.dumps(r, default=float) + "\n")
            n += 1
print("written", OUT, n)
