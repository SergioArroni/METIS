# Benchmark of generators

Code of the benchmark of twelve generators (Sections 6.1 and 6.2 of the METIS paper) on the five
datasets, Telco, Cardio, HR, Airbnb and Adult. The generators and their parameters, the metrics and
the schema of each dataset are those of `metis/configs/config_<dataset>.yaml`, and
`../validators/run_all.sh` evaluates the five with `evaluate_metis.py`.

## How it is run

1. **Synthetic tables.** `run_generators.py run <dataset> <generator>` runs
   `metis.sota_models.comparison.orchestrator.BenchmarkOrchestrator` (`run_benchmark`) with that
   generator, which splits each real table per seed (42 to 46) into training, control holdout and
   unseen parts, 60/20/20 and stratified by the target in classification
   (`metis.shared.splits.split_real`), trains the generator on the training part and saves its
   synthetic table, of the size of the unseen part. `real_data` returns the unseen part. Each
   generator is a separate process. Adult needs `run_generators.py prepare-adult` first, which
   writes `adult.csv`, the clean copy of `adult_test.csv`.
2. **Splits and manifest.** `run_generators.py manifest` writes the three parts of each seed and the
   manifest for every dataset run, and checks that `real_data` returned the unseen part.
3. **Calibration and evaluation.** `evaluate_metis.py cal <dataset>` calibrates METIS once per
   real table, with the same split function and calibration seeds that never coincide with the
   seeds of the benchmark. `evaluate_metis.py eval <dataset> <out.jsonl> [i/n]` then evaluates
   the saved synthetic tables against their training part, with their holdout, and stores every
   score of the hierarchy and every metric (`i/n` runs only part `i` of `n`).
4. **Tables of the paper.** `reaggregate_benchmark.py <results dir> <cache dir> <out dir>` builds the
   scores per seed, the median (IQR) per dataset and generator, the Friedman tests and the
   harmonization ablation, and `latex_rows.py` the rows of the tables of the paper.

## Inputs and outputs

`run_generators.py` writes the generator runs to `$METIS_BENCH_RUNS` (default
`$METIS_BENCH_WORK/runs`), where `evaluate_metis.py` and `../validators/evaluate_benchmark.py` read them:

- `full/<dataset>/<generator>/`: the output of `run_benchmark` for each generator
  (`config.yaml` and `benchmark_results.json`, with the path of each synthetic table);
- `splits/<dataset>/seed<s>_{train,holdout,unseen}.csv`: the three parts of each real table for
  each seed;
- `splits/manifest.json`: per dataset, its `target`, `task_type` and `schema`, and under `generators`
  the path of the synthetic table of each generator and seed.

`evaluate_metis.py` writes its configurations and its calibration cache to
`$METIS_BENCH_WORK/benchmark/conf` and `$METIS_BENCH_WORK/benchmark/cache`, and `run_all.sh` writes
the evaluations to `$METIS_BENCH_WORK/benchmark/res/m_<dataset>_<i>.jsonl`, which are the inputs of
`reaggregate_benchmark.py`.

## Files

| File | Content |
|---|---|
| `run_generators.py` | Clean copy of Adult, generator runs, splits and manifest |
| `evaluate_metis.py` | Calibration and evaluation of the saved synthetic tables with METIS |
| `reaggregate_benchmark.py` | Scores per seed, medians, Friedman and Nemenyi, harmonization ablation |
| `latex_rows.py` | Rows of the benchmark tables of the paper |

The comparison of METIS with SDMetrics, SynthEval and synthcity on these same synthetic tables,
with the rank each validator gives to `real_data` (Section 6.3, Table 12), is in
[`../validators`](../validators/README.md) (`evaluate_benchmark.py`, `analyze_benchmark.py`).
