"""Figures of the bank without the 15 cases labelled "validez": Table 2 (combinations of operators) and type ladder.

Usage: without_validity.py <factorial.json> <dir_res_tax3>

factorial.json is written by operator_factorial.py; <dir_res_tax3> holds metis.jsonl, metis_n0.jsonl,
metis_n2.jsonl and metis_plano_todos.jsonl (see type_ladder.py).
"""
import json
import sys
from collections import defaultdict

import numpy as np

F = json.load(open(sys.argv[1]))
rows = F if isinstance(F, list) else F.get("rows") or F.get("resultados") or list(F.values())[0]
by = {r["combo"]: r for r in rows}
print("keys", [k for k in rows[0] if "valid" in k or k.endswith("_comp") or k in ("banco_general", "banco_n")])
base = ["mean", "mean", "ssd@3", "ssd@3"]
print("\nTable 2 without validity: level, operator, overall, validity detected by the composite, overall without validity, n without validity")
for lv in range(4):
    for op in ("median", "mean", "ssd@3"):
        c = list(base)
        c[lv] = op
        r = by.get("/".join(c))
        if r is None:
            print("missing", c)
            continue
        v, nv = r.get("banco_validez_comp"), r.get("banco_validez_n")
        print(f"  L{lv + 1} {op:7} {r['banco_general']:4} {v} {r['banco_general'] - (v or 0):4} of {r['banco_n'] - (nv or 0)}"
              f"   fid {r.get('banco_fidelity_comp')}/{r.get('banco_fidelity_n')} util {r.get('banco_utility_comp')}/{r.get('banco_utility_n')} priv {r.get('banco_privacy_comp')}/{r.get('banco_privacy_n')}"
              f"  uniform noise {r.get('uniform_noise'):.3f}")
# is the order of the operators at each level the same in every combination, without validity?
gen = {c: r["banco_general"] - (r.get("banco_validez_comp") or 0) for c, r in by.items()}
print("\ncombinations", len(gen), "maximum without validity", max(gen.values()), "METIS", gen["/".join(base)])
lam = {}
for c, g in gen.items():
    p = c.split("/")
    if p[:2] == ["mean", "mean"] and p[2] == p[3] and p[2].startswith("ssd"):
        lam[p[2]] = g
print("mean/mean/ssd@λ/ssd@λ without validity:", dict(sorted(lam.items())))

# type ladder without validity
W = sys.argv[2].rstrip("/") + "/"
LV = {"0": "metis_n0.jsonl", "1": "metis_plano_todos.jsonl", "2": "metis_n2.jsonl", "3": "metis.jsonl"}
NOTAS = ["composite", "fidelity", "utility", "privacy", "validez"]


def stats(f, nota):
    by = defaultdict(dict)
    for l in open(W + f):
        r = json.loads(l)
        by[r["dataset"]][(r["muestra"], r["defecto"])] = r
    drop, sd, fam = {}, {}, {}
    for ds, d in by.items():
        g = [d[(k, "bueno")].get(nota) for k in range(5)]
        if any(x is None for x in g):
            continue
        g = np.array(g, float)
        sd[ds] = float(g.std(ddof=1))
        for n in sorted({n for _, n in d if n != "bueno"}):
            v = [d[(k, n)].get(nota) for k in range(5) if (k, n) in d]
            v = [x for x in v if x is not None]
            fam[(ds, n)] = d[(0, n)].get("familia_defecto")
            if v:
                drop[(ds, n)] = float(np.median(g.mean() - np.array(v, float)))
    return drop, sd, fam


S = {lv: {n: stats(f, n) for n in NOTAS} for lv, f in LV.items()}
fam = S["3"]["composite"][2]
cases = sorted(c for c in S["3"]["composite"][0] if fam[c] != "validez")
print("\nladder without validity, cases", len(cases))
sd3 = S["3"]["composite"][1]
for lv in LV:
    def z(nota, c, fix=None):
        drop, sd, _ = S[lv][nota]
        if c not in drop:
            return -9
        return drop[c] / max((fix or sd)[c[0]], 0.005)
    gen_ = sum(z("composite", c) >= 3 for c in cases)
    alg = sum(max(z(n, c) for n in NOTAS) >= 3 for c in cases)
    eq = sum(z("composite", c, sd3) >= 3 for c in cases)
    print(f"  n{lv} overall {gen_}  most favourable {alg}  overall with the noise of the full schema {eq}")
