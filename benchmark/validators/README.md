# Benchmark of validators

Code that builds the bank of tables with known defects of the METIS paper (Appendix D.1), evaluates
it with METIS, SDMetrics, SynthEval and synthcity, and compares the four validators (Section 6.3,
Tables 10 to 12). The same folder holds the studies of METIS that reuse the bank.

## How the bank is built

The bank covers the five datasets. Airbnb has a continuous target (the price), so its dates become
seconds before the defects are applied, SynthEval runs its `fast_eval` preset and synthcity its
regression task, and the study of alternative metrics has no broken trio (Airbnb has no trio of
categorical columns with up to 8 levels) and no utility candidates, which are for classification.

1. **Split.** Each real table (up to 8,000 rows) is split once, with seed 0 and stratified by the
   target, into A (a quarter, the training table the synthetic one is compared with), H (a quarter,
   the control holdout) and B (the rest, a reserve).
2. **Clean tables.** Five clean tables per dataset are samples of B of the size of A, stratified
   by the target and without replacement. They are real rows that are not in A, so they play a
   perfect generator.
3. **Defects.** Each defect is applied to each clean table, and each defect has the dimension it
   should lower (fidelity, utility or privacy). A defect with no column to act on in a dataset, such
   as ordinal defects in Telco, is not generated there. The list of defects and what each does is in
   the docstrings of `make_cases.py`, `make_cases_het.py` and `make_cases_dose.py`. `make_cases_het.py`
   also writes three defects that break declared rules (values off the grid of a discrete column,
   invented levels, values out of range), labelled `validez`; they are left out of the counts of
   the paper, which `type_study/without_validity.py` and `type_study/without_validity_recount.py`
   recompute.
4. **Calibration.** METIS is calibrated once per dataset, as in Section 4.2, on the whole real table
   (A, H and B, saved as `full.pkl` by `make_cases_het.py`), with samples of as many rows as A split
   in thirds (`calibration.split`), the size of what is evaluated.

## How detection is measured

Every validator is run on the five clean tables and on every defective table. For each published
score and each defect,

    z_k = (mean of the 5 clean scores − score of the defect applied to clean table k) / sd of the 5 clean scores

with a floor of 0.005 for the standard deviation, and the defect counts as detected when the median
of z_k over the five samples is at least 3. The criterion is relative to the noise of the clean
tables of each dataset, so no threshold is carried over between datasets or validators. Each
validator is measured with its overall score (METIS composite, SDMetrics Quality, the mean of all
SynthEval or synthcity metrics), with its score of the dimension the defect should lower when it
publishes one, and with the most favourable of all the aggregate scores it publishes.

## How it is run

`run_all.sh` runs everything, from the root of the repository or from anywhere else: generation of
the cases, calibrations and a queue of single-thread jobs, for the bank and for the METIS evaluation
of the generator benchmark. It writes to `$METIS_BENCH_WORK` (default `./bench_work`):

| Directory | Content |
|---|---|
| `validators/cases/<dataset>` | The bank: A, H, B, `full.pkl`, `meta.json` and one pickle per sample and defect |
| `validators/cases_alt/<dataset>` | Cases of the study of alternative metrics |
| `validators/res2`, `validators/res_sc` | SDMetrics and SynthEval results, and synthcity results |
| `validators/res_estudio` | Candidate metrics on the bank and on the alternative cases |
| `metis/res`, `metis/res_estudio` | METIS (`metis.jsonl`) and METIS without types (`metis_plano_todos.jsonl`) on the bank, and METIS on the alternative cases |
| `metis/pu`, `metis/nuances` | Cases and METIS results of the privacy and utility bank and of the local nuances |
| `metis/res/metis_n0.jsonl`, `metis/res/metis_n2.jsonl` | METIS on the bank with levels 0 and 2 of the type schema (`type_ladder.py`) |
| `seeds/s<n>` | METIS, SDMetrics, SynthEval and synthcity on the bank with the evaluation seed shifted by `n` (`EXTRA_SEEDS`, 1000 and 2000 in the paper) |
| `metis/conf`, `metis/conf4` | Configurations written by `metis_bank.py` |
| `benchmark/res` | METIS on the synthetic tables of the generator benchmark (see [`../models`](../models/README.md)) |
| `log` | Logs, the job queue, errors and counts |

The analysis scripts take their inputs and outputs as arguments; the usage line of each one is at the
top of its docstring. `reaggregate_bank.py` re-aggregates the stored METIS results with the installed
taxonomy, and the analyses of the paper read those re-aggregated files (by convention
`metis/res_tax3/` and `metis/res_estudio_tax3/`).

SDMetrics 0.32 and SynthEval 1.7.3 run in one environment (numpy 2, `PY_SDV`) and synthcity 0.2.12 in
another (numpy 1, `PY_SC`), which reads the CSV copies written by `to_csv.py`.

## Scripts

| Script | What it does |
|---|---|
| `make_cases.py` | Split, clean tables and the first defects (shifts, scales, tails, broken relations, labels, copies) |
| `make_cases_het.py` | Heterogeneity defects and the rule-breaking defects; writes B and the table used for calibration |
| `make_cases_dose.py` | Ordinal distance and dose ladders (copies, labels, shifts) |
| `make_cases_alt_metrics.py` | Defects for the supporting study of alternative metrics |
| `make_cases_privutil.py`, `make_cases_nuances.py` | Privacy and utility bank, and local nuances (supporting studies) |
| `to_csv.py` | CSV copies for the synthcity environment |
| `metis_bank.py` | METIS on a dataset of the bank; `FLAT=1` without types, `EXTRA_UTILITY=1` for the privacy and utility bank, `SCHEMA_LEVEL=0` or `2` for the levels 0 and 2 of the type schema, `SCHEMA_LEVEL=inf` with the schema METIS infers, `SEED_OFFSET=<n>` for another evaluation seed |
| `evaluate_bank.py` | SDMetrics, SynthEval or synthcity on a dataset of the bank; `SEED_OFFSET=<n>` for another evaluation seed |
| `candidate_metrics.py` | Candidate metrics of the supporting study of alternative metrics |
| `reaggregate.py`, `reaggregate_bank.py` | Re-aggregation of stored METIS results with the installed taxonomy |
| `analyze_detection.py`, `analyze_synthcity.py` | Detection tables of the bank (Section 6.3) |
| `defect_breakdown.py` | z of one defect at every level of the METIS hierarchy, down to each metric |
| `evaluate_benchmark.py`, `analyze_benchmark.py` | SDMetrics, SynthEval and synthcity on the synthetic tables of the generator benchmark, and the rank each validator gives to `real_data` against METIS (Section 6.3, Table 12) |
| `harmonization_ablation.py` | Sensitivity to the harmonization families and their scale (Section 4.1) |
| `operator_factorial.py` | The 4,096 combinations of aggregation operators and values of λ (Section 4.3, Table 2) |
| `analyze_warning.py`, `analyze_dilution.py` | Per-metric warning and dilution of single-metric defects (Section 4.3) |
| `regroup_metrics.py`, `analyze_metrics.py` | Grouping of the metrics and usefulness of each one (supporting study) |
| `analyze_nuances.py`, `analyze_privacy_utility.py`, `analyze_alt_metrics.py` | Local nuances, privacy and utility bank, and alternative metrics (supporting studies) |
| `type_ladder.py` | Detections of the bank for each level of the type schema (Section 5) |
| `run_all.sh` | The whole run: generation, calibrations and the queue of single-thread jobs, with the levels 0 and 2 of the type schema and the extra seeds |

## Studies of METIS on the bank

- `operator_study/`: the representation of ordinal columns (`ordinal_study.py`, Appendix D.2) and
  the aggregation operators of each level of the hierarchy, with ordinal defects and injected leaks
  (`privacy_study.py`, `aggregation_floors.py`, `family_floors.py`, `analyze_privacy.py`,
  Section 4.3). `run_operators.sh` runs them in `$METIS_BENCH_WORK/operators`.
- `type_study/`: defects that only break what the type of a column declares, evaluated with the
  full schema and with simpler ones (`make_type_cases.py`, `analyze_types.py`, `run_types.sh`,
  Section 5); the counts of the bank by dimension (`bank_by_dimension.py`) and without the
  rule-breaking cases (`without_validity.py`, `without_validity_recount.py`); and the utility signal
  of HR with each schema (`hr_utility_signal.py`). `run_types.sh` writes to `$METIS_BENCH_WORK/types`.
