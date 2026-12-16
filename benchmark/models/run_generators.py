"""Synthetic tables of the generator benchmark, and the splits and manifest that evaluate_metis.py reads.

Usage: run_generators.py prepare-adult                adult.csv, the clean copy of adult_test.csv
       run_generators.py run <dataset> <generator>    trains the generator and saves its synthetic tables
       run_generators.py manifest                     splits/<dataset>/seed<s>_{train,holdout,unseen}.csv
                                                      and splits/manifest.json for every dataset run

Paths (environment variables):
  METIS_BENCH_DATA  real CSV files (default data/real)
  METIS_BENCH_RUNS  output (default $METIS_BENCH_WORK/runs, and METIS_BENCH_WORK defaults to ./bench_work)

- prepare-adult: adult_test.csv without its second line, without Education_Num (a numeric code of
  Education) and with the text values stripped of spaces and of the final period of the target.
- run: the configuration of the dataset in the package (metis/configs/config_<dataset>.yaml) with only that
  generator, written to full/<dataset>/<generator>/config.yaml; BenchmarkOrchestrator.run_benchmark splits the
  real table for each seed (42 to 46) into training, control holdout and unseen parts, 60/20/20 and stratified
  by the target in classification, trains the generator on the training part and saves its synthetic table.
  Each generator is a separate process, so they can run in parallel.
- manifest: repeats what run_benchmark does before training (the real table restricted to the schema,
  prepare_reference, the view the generators see and split_real) and writes the three parts of each seed as
  METIS evaluates them, with dates restored.  For each dataset it lists the synthetic table of each generator
  and seed (the latest run with the five seeds) and checks that real_data returned the unseen part.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

import metis

DATA = Path(os.environ.get("METIS_BENCH_DATA", "data/real"))
BASE = Path(os.environ.get("METIS_BENCH_RUNS", Path(os.environ.get("METIS_BENCH_WORK", "bench_work")) / "runs"))
CONFIGS = Path(metis.__file__).resolve().parent / "configs"
MODE = sys.argv[1]

if MODE == "prepare-adult":
    real = pd.read_csv(DATA / "adult_test.csv", skiprows=[1], skipinitialspace=True)
    real = real.drop(columns=["Education_Num"])
    for c in real.columns:
        if real[c].dtype == object:
            real[c] = real[c].str.strip().str.rstrip(".")
    real.to_csv(DATA / "adult.csv", index=False)
    print("adult", real.shape, real["Target"].value_counts().to_dict())

elif MODE == "run":
    from metis.sota_models.comparison.orchestrator import BenchmarkOrchestrator

    ds, gen = sys.argv[2], sys.argv[3]
    cfg = yaml.safe_load(open(CONFIGS / f"config_{ds}.yaml", encoding="utf-8"))
    out = BASE / "full" / ds / gen
    out.mkdir(parents=True, exist_ok=True)
    cfg["data"]["real"] = str((DATA / Path(cfg["data"]["real"]).name).resolve())
    gens = [g for g in cfg["benchmark"]["generators"] if g["name"] == gen]
    if not gens:
        sys.exit(f"{gen} is not a generator of config_{ds}.yaml")
    cfg["benchmark"].update({"generators": gens, "output_dir": str(out)})
    cfg.setdefault("report", {})["output_dir"] = str(out / "reports")
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    BenchmarkOrchestrator(str(out / "config.yaml")).run_benchmark()
    print("done", ds, gen, flush=True)

elif MODE == "manifest":
    from metis.application.pipeline.preprocessor import DataPreprocessor
    from metis.domain.entities import DatasetSpec
    from metis.infrastructure.io.loaders import load_csv
    from metis.shared.config_utils import none_safe
    from metis.sota_models.comparison.orchestrator import DEFAULT_SPLIT, GeneratorTrainingView, split_real

    full, out = BASE / "full", BASE / "splits"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for ds_dir in sorted(p for p in full.iterdir() if p.is_dir()):
        ds = ds_dir.name
        gen_dirs = sorted(p for p in ds_dir.iterdir() if p.is_dir() and not p.name.startswith("_") and (p / "config.yaml").exists())
        if not gen_dirs:
            continue
        cfg = yaml.safe_load((gen_dirs[0] / "config.yaml").read_text(encoding="utf-8"))
        bench = cfg["benchmark"]
        tmpl = copy.deepcopy(cfg)
        tmpl.pop("benchmark", None)
        data = tmpl["data"]
        target, task = none_safe(data.get("target")), none_safe(data.get("task_type"))
        raw = load_csv(data["real"], sep=data.get("real_separator", ","))
        raw = raw[[c for c in data["schema"] if c in raw.columns]]
        ref = DataPreprocessor().prepare_reference(raw, tmpl, DatasetSpec(target=target, task_type=task))
        view = GeneratorTrainingView(ref.real_clean, ref.schema_cfg)
        train_data = view.train_data
        seeds = [cfg.get("reproducibility", {}).get("seed", 42) + i for i in range(bench.get("n_runs", 5))]
        split = tuple(bench.get("split", DEFAULT_SPLIT))
        (out / ds).mkdir(exist_ok=True)
        info = {"target": target, "task_type": task, "split": split, "seeds": seeds,
                "rows_after_cleaning": len(train_data), "schema": data["schema"], "generators": {}, "sizes": {}}
        for s in seeds:
            tr, ho, un = split_real(train_data, s, split, stratify_by=target if task != "regression" else None)
            for name, part in (("train", tr), ("holdout", ho), ("unseen", un)):
                view.restore(part).to_csv(out / ds / f"seed{s}_{name}.csv", index=False)
            info["sizes"][s] = [len(tr), len(ho), len(un)]
        for g in gen_dirs:
            best = None
            for run in sorted((g / "synthetic_artifacts").glob("*/*")):
                files = {s: run / f"{g.name}_seed{s}.csv" for s in seeds}
                if all(f.exists() for f in files.values()):
                    best = files
            info["generators"][g.name] = {s: str(f) for s, f in best.items()} if best else None
        same = {}
        for s, f in (info["generators"].get("real_data") or {}).items():
            a = pd.read_csv(f)
            b = pd.read_csv(out / ds / f"seed{s}_unseen.csv")
            key = list(b.columns)
            same[s] = bool(len(a) == len(b) and a[key].astype(str).sort_values(key).reset_index(drop=True).equals(
                b[key].astype(str).sort_values(key).reset_index(drop=True)))
        info["unseen_equals_real_data"] = same
        manifest[ds] = info
        print(ds, "rows", len(train_data), "sizes", info["sizes"], "unseen == real_data", same,
              "without complete synthetic tables:", [g for g, v in info["generators"].items() if v is None], flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    print("manifest:", out / "manifest.json")

else:
    sys.exit(__doc__)
