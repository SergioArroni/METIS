# Benchmarks of the METIS paper

- [`models/`](models/README.md): the benchmark of twelve generators (Sections 6.1 and 6.2), with
  the code that evaluates it with METIS and builds its tables. The generators themselves are in the
  package, `metis.sota_models`.
- [`validators/`](validators/README.md): the bank of known defects (Appendix D.1) and the comparison
  of METIS with SDMetrics, SynthEval and synthcity (Section 6.3), with the code that builds the bank
  and evaluates it, and the studies of METIS that reuse the bank: harmonization (Section 4.1),
  aggregation operators (Section 4.3), column types (Section 5) and the representation of ordinal
  columns (Appendix D.2).

Both benchmarks use the five datasets of the paper, Telco, Cardio, HR, Airbnb and Adult, each with its
configuration in the package (`metis/configs/config_<dataset>.yaml`). Inside the scripts HR is called
`rrhh`, the name of its configuration.

Only the code is kept here. The datasets and the results are not redistributed.

## Running the scripts

The scripts are run from the root of the repository, with METIS importable (`pip install -e .` or
`PYTHONPATH=.`). Paths that are not arguments come from environment variables:

| Variable | Default | Content |
|---|---|---|
| `METIS_BENCH_DATA` | `data/real` | Real CSV files: `telco.csv`, `cardio_train.csv`, `rrhh.csv`, `airbnb_barcelona.csv`, `adult_test.csv` and `adult.csv`, the clean copy of `adult_test.csv` that `models/run_generators.py prepare-adult` writes |
| `METIS_BENCH_WORK` | `bench_work` | Work directory where the cases, configurations, calibrations and results are written |
| `METIS_BENCH_RUNS` | `$METIS_BENCH_WORK/runs` | Output of the generator benchmark (see [`models/`](models/README.md)) |

The METIS configurations and the calibration cache are taken from the installed package
(`metis/configs`, `metis/calibrate/cache`). The shell scripts (`validators/run_all.sh`,
`validators/operator_study/run_operators.sh`, `validators/type_study/run_types.sh`) also read `PY`
(the Python with METIS), `PY_SDV` and `PY_SC` (the Pythons with SDMetrics and SynthEval, and with
synthcity) and `JOBS` (parallel single-thread jobs).

Some keys and values of the result files are kept in Spanish because the scripts read them from one
another: the record keys (`muestra` sample, `defecto` defect, `familia_defecto` family of the defect,
`metricas` metrics, `jerarquia` hierarchy, `validador` validator, `generador` generator, `semilla`
seed, `segundos` seconds), the identifiers of the defects (`bueno` is the clean table) and the names
of a few result files.
