# Benchmark of generators

Code of the benchmark of twelve generators on Telco, Cardio, HR and Airbnb (Sections 6.1 and
6.2 of the METIS paper). The scripts are the ones that produced the results of the paper, kept as
they were run; their paths point to the machine where they ran (`/home/ubuntu/...`).

## How it is run

1. **Synthetic tables.** `metis.sota_models.comparison.orchestrator.BenchmarkOrchestrator`
   (`run_benchmark`) splits each real table per seed (42 to 46) into training, control holdout and
   unseen parts, 60/20/20 and stratified by the target (`metis.shared.splits.split_real`), trains
   each generator on the training part and saves its synthetic table, of the size of the unseen part.
   `real_data` returns the unseen part.
2. **Calibration and evaluation.** `evalua_bench_metis.py cal <dataset>` calibrates METIS once per
   real table, with the same split function and calibration seeds that never coincide with the
   seeds of the benchmark. `evalua_bench_metis.py eval <dataset> <out.jsonl> [i/n]` then evaluates
   the saved synthetic tables against their training part, with their holdout, and stores every
   score of the hierarchy and every metric.
3. **Tables of the paper.** `reagrega_bench.py` builds the scores per seed,
   the median (IQR) per dataset and generator, the Friedman tests and the harmonization ablation, and
   `filas_latex.py` the rows of the tables of the paper.

## Files

| File | Content |
|---|---|
| `evalua_bench_metis.py` | Calibration and evaluation of the saved synthetic tables |
| `reagrega_bench.py` | Scores per seed, medians, Friedman and Nemenyi |
| `filas_latex.py` | Rows of the benchmark tables of the paper |

The comparison of METIS with SDMetrics, SynthEval and synthcity on these same synthetic tables is
in [`../validators`](../validators/README.md) (`evalua_bench.py`, `analiza_e5.py`).
