"""Reads pisos_privacy.csv (from family_floors.py): leaks against the control, per rule.

Usage: analyze_privacy.py <dir>
"""

import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
r = pd.read_csv(d / "pisos_privacy.csv")
keys = [c for c in r.columns if c.count("/") == 2 and "|" not in c]
fugas = r[r.defecto != "control_sin_fuga"]
ctrl = r[r.defecto == "control_sin_fuga"]
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)

print("=== leaks: detected (z ≥ 3), not detected (z < 2); control: false alarms (z ≥ 3) ===")
print(pd.DataFrame({
    "leaks_detected": (fugas[keys] >= 3).mean().round(3),
    "leaks_not_detected": (fugas[keys] < 2).sum(),
    "control_false_alarms": (ctrl[keys] >= 3).sum(),
    "median_z_leaks": fugas[keys].median().round(1),
}))

orden = ["copias_1", "copias_5", "copias_10", "copias_25", "copias_100", "casi_copias_10", "casi_copias_25",
         "control_sin_fuga"]
print("\n=== how much the privacy score drops (Δ, mean of the 4 tables) per leak and rule ===")
dl = r.groupby("defecto")[[k + "|delta" for k in keys]].mean().reindex(orden)
dl.columns = keys
print(dl.round(3))
print("\n=== z per leak and rule (median of the 4 tables) ===")
print(r.groupby("defecto")[keys].median().reindex(orden).round(1))
print("\n=== z per table, copies of 5% and 10% ===")
print(r[r.defecto.isin(["copias_5", "copias_10"])].set_index(["defecto", "dataset"])[keys].round(1))
