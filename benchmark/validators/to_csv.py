"""CSV copy of the cases of a dataset (for the synthcity environment, with numpy 1).

Usage: to_csv.py <cases_dir>/<dataset>
Each <name>.pkl becomes <name>.csv.gz without identifiers, with categorical columns as text and numeric ones as
float, the same cleaning that evaluate_bank.py applies for SDMetrics and SynthEval.
"""
import json
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
meta = json.load(open(d / "meta.json"))
cat_cols = meta["cat_cols"]
ids = [c for c, s in meta["schema"].items() if (s if isinstance(s, str) else s.get("type")) == "id"]
n = 0
for f in sorted(d.glob("*.pkl")):
    df = pd.read_pickle(f).drop(columns=ids, errors="ignore")
    for c in df.columns:
        df[c] = df[c].astype(str) if c in cat_cols else pd.to_numeric(df[c], errors="coerce").astype(float)
    df.to_csv(d / (f.stem + ".csv.gz"), index=False)
    n += 1
print(d.name, n)
