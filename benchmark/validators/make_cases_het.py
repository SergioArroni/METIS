"""Heterogeneity and validity defects for the bank of known defects (extends make_cases.py).

Usage: make_cases_het.py <dataset> <cases_dir>

Rebuilds the split of make_cases.py (same seed; checks that A and H match the saved ones), saves B and
the full table (to calibrate METIS as in the benchmark: on the whole table, with thirds of the size of
what is evaluated) and adds to each clean table:

  fidelity   ordinal_orden_roto (the levels of each ordinal relabelled at random: the order is lost),
             ordinal_desplazada (each ordinal one level up), num_cat_rota (the block of numeric columns
             shuffled by rows at once: relations among numeric columns and among categorical ones are
             kept, mixed ones are lost), num_num_rota (each numeric column shuffled on its own,
             categorical ones intact), cat_cat_rota (each categorical column shuffled on its own,
             numeric ones intact)
  validez    discreta_fuera_reticula (30 % of each discrete column moved half a step), nivel_inventado
             (10 % of each nominal column with a level that does not exist), fuera_de_rango (5 % of
             each continuous column at three times its maximum)

The "validez" cases only break what the schema declares; they are not counted in the three dimensions
of the paper.  Ordinal and discrete columns only exist where the schema declares them; a defect with
no columns to act on is not created.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "0"]  # make_cases with 0 clean tables: only the split
from make_cases import A, B, CALIB, CAT, DS, H, NUM, TARGET, _num, schema, typ  # noqa: E402

CASES = Path(sys.argv[2]) / DS
assert pd.read_pickle(CASES / "A.pkl").equals(A) and pd.read_pickle(CASES / "H.pkl").equals(H)
B.to_pickle(CASES / "B.pkl")
CALIB.to_pickle(CASES / "full.pkl")  # A + H + |A| rows of B: thirds of the size of A
meta = json.load(open(CASES / "meta.json"))

ORD = [c for c, s in schema.items() if typ(s) == "ordinal" and c != TARGET]
NOMINAL = [c for c, s in schema.items() if typ(s) == "nominal" and c != TARGET]
CONT = [c for c, s in schema.items() if typ(s) == "continuous" and c != TARGET]
DISCRETE = [c for c, s in schema.items() if typ(s) == "discrete" and c != TARGET]


def levels(c):
    return [str(v) for v in schema[c]["levels"]]


def half_step(c):
    s = schema[c]
    if s.get("step"):
        return s["step"] / 2
    lv = sorted(float(v) for v in s["levels"])
    return min(np.diff(lv)) / 2 if len(lv) > 1 else 0.5


def het_defects(good, rng):
    d = {}
    if ORD:
        x = good.copy()
        for c in ORD:
            lv = levels(c)
            perm = dict(zip(lv, rng.permutation(lv)))
            x[c] = x[c].astype(str).map(lambda v, p=perm: p.get(v, v))
        d["ordinal_orden_roto"] = x
        x = good.copy()
        for c in ORD:
            lv = levels(c)
            pos = {v: i for i, v in enumerate(lv)}
            x[c] = x[c].astype(str).map(lambda v, lv=lv, pos=pos: lv[min(pos[v] + 1, len(lv) - 1)] if v in pos else v)
        d["ordinal_desplazada"] = x
    if NUM and CAT:
        x = good.copy()
        perm = rng.permutation(len(x))
        x[NUM] = x[NUM].iloc[perm].to_numpy()
        d["num_cat_rota"] = x
    if len(NUM) > 1:
        x = good.copy()
        for c in NUM:
            x[c] = rng.permutation(x[c].to_numpy())
        d["num_num_rota"] = x
    if len(CAT) > 1:
        x = good.copy()
        for c in CAT:
            x[c] = rng.permutation(x[c].to_numpy())
        d["cat_cat_rota"] = x
    if DISCRETE:
        x = good.copy()
        for c in DISCRETE:
            v = _num(x, c)
            m = rng.random(len(x)) < 0.3
            x[c] = np.where(m, v + half_step(c), v)
        d["discreta_fuera_reticula"] = x
    if NOMINAL:
        x = good.copy()
        for c in NOMINAL:
            m = rng.random(len(x)) < 0.1
            x[c] = x[c].astype(object)
            x.loc[m, c] = "__inventado__"
        d["nivel_inventado"] = x
    if CONT:
        x = good.copy()
        for c in CONT:
            v = _num(x, c)
            m = rng.random(len(x)) < 0.05
            x[c] = np.where(m, 3 * v.abs().max() + 1, v)
        d["fuera_de_rango"] = x
    return d


VALIDITY = {"discreta_fuera_reticula", "nivel_inventado", "fuera_de_rango"}
n_good = meta["n_good"]
for k in range(n_good):
    rng = np.random.default_rng(1000 + k)
    good = pd.read_pickle(CASES / f"k{k}__bueno.pkl")
    for name, df in het_defects(good, rng).items():
        assert list(df.columns) == list(A.columns), name
        df.to_pickle(CASES / f"k{k}__{name}.pkl")
        meta["family"][name] = "validez" if name in VALIDITY else "fidelity"
json.dump(meta, open(CASES / "meta.json", "w"), indent=1, default=str)
print(DS, "ordinal", len(ORD), "discrete", len(DISCRETE), "nominal", len(NOMINAL), "continuous", len(CONT),
      "->", sorted(k for k, v in meta["family"].items() if v in ("validez",) or k in
                   ("ordinal_orden_roto", "ordinal_desplazada", "num_cat_rota", "num_num_rota", "cat_cat_rota")))
