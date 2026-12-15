# Benchmark of generators

Code of the benchmark of twelve generators (Sections 6.1 and 6.2 of the METIS paper). The table
scripts cover the five datasets, Telco, Cardio, HR, Airbnb and Adult. `evaluate_metis.py` takes the
metrics of each dataset from `metis/configs/config_<dataset>.yaml`, and `../validators/run_all.sh`
evaluates Telco, Cardio, HR and Airbnb with it.

## How it is run

1. **Synthetic tables.** `metis.sota_models.comparison.orchestrator.BenchmarkOrchestrator`
   (`run_benchmark`) splits each real table per seed (42 to 46) into training, control holdout and
   unseen parts, 60/20/20 and stratified by the target (`metis.shared.splits.split_real`), trains
   each generator on the training part and saves its synthetic table, of the size of the unseen part.
   `real_data` returns the unseen part.
2. **Calibration and evaluation.** `evaluate_metis.py cal <dataset>` calibrates METIS once per
   real table, with the same split function and calibration seeds that never coincide with the
   seeds of the benchmark. `evaluate_metis.py eval <dataset> <out.jsonl> [i/n]` then evaluates
   the saved synthetic tables against their training part, with their holdout, and stores every
   score of the hierarchy and every metric (`i/n` runs only part `i` of `n`).
3. **Tables of the paper.** `reaggregate_benchmark.py <results dir> <cache dir> <out dir>` builds the
   scores per seed, the median (IQR) per dataset and generator, the Friedman tests and the
   harmonization ablation, and `latex_rows.py` the rows of the tables of the paper.

## Inputs and outputs

`evaluate_metis.py` and `../validators/evaluate_benchmark.py` read the generator runs from
`$METIS_BENCH_RUNS` (default `$METIS_BENCH_WORK/runs`):

- `full/<dataset>/<generator>/`: the output of `run_benchmark` for each generator
  (`config.yaml` and `benchmark_results.json`, with the path of each synthetic table);
- `splits/<dataset>/seed<s>_{train,holdout,unseen}.csv`: the three parts of each real table for
  each seed;
- `splits/manifest.json`: per dataset, its `target`, `task_type` and `schema`, and under `generators`
  the path of the synthetic table of each generator and seed.

The splits and the manifest are written from the output of `run_benchmark`; that step is not part of
this folder. `evaluate_metis.py` writes its configurations and its calibration cache to
`$METIS_BENCH_WORK/benchmark/conf` and `$METIS_BENCH_WORK/benchmark/cache`, and `run_all.sh` writes
the evaluations to `$METIS_BENCH_WORK/benchmark/res/m_<dataset>_<i>.jsonl`, which are the inputs of
`reaggregate_benchmark.py`.

## Files

| File | Content |
|---|---|
| `evaluate_metis.py` | Calibration and evaluation of the saved synthetic tables with METIS |
| `reaggregate_benchmark.py` | Scores per seed, medians, Friedman and Nemenyi, harmonization ablation |
| `latex_rows.py` | Rows of the benchmark tables of the paper |

The comparison of METIS with SDMetrics, SynthEval and synthcity on these same synthetic tables,
with the rank each validator gives to `real_data` (Section 6.3, Table 12), is in
[`../validators`](../validators/README.md) (`evaluate_benchmark.py`, `analyze_benchmark.py`).
