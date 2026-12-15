# Evaluate a synthetic table

## From the command line

```bash
metis evaluate --config config.yaml
```

The config needs `data.real`, `data.synthetic`, a `schema` and `metrics`. Add `data.holdout` for privacy, a `calibration` section for calibrated scores, and a `report` section to write files. See [Configuration](../getting-started/configuration.md).

The command prints the composite score and one line per entry of `calibration_warnings`. It exits with 1 and an `Error:` message if anything fails.

## From Python

```python
from metis import Evaluator, evaluate_from_config

summary = evaluate_from_config("config.yaml")            # same as the CLI

ev = Evaluator()
summary = ev.evaluate(real_df, synth_df, config, holdout=holdout_df)
```

The DataFrame API is described in [Python SDK](../reference/sdk.md). It reads no files and writes no reports, and it caches the preprocessed real table between calls.

## Before you run

- [x] **Train / holdout split.** The real table in `data.real` should be the rows the generator was trained on, and `data.holdout` real rows it never saw. Without a holdout the dataset-based privacy metrics are `not_applicable`.
- [x] **Schema reviewed.** Draft it with `metis infer-schema`, then declare ordinals with their `levels`.
- [x] **Target.** `data.target` (and `task_type`) are required for utility. Without a target, the utility metrics are `not_applicable`.
- [x] **Calibration.** Without a `calibration` section the scores are harmonized but not calibrated.
- [x] **Table sizes.** Real and synthetic are compared at the size of the smaller one (the larger is subsampled). If both are much larger than the calibration parts, the calibrated scores are optimistic and the run warns.

## Reading the result

### Scores

| Key | Meaning |
|---|---|
| `composite_score` | The three dimensions combined with `ssd` (λ = 3) |
| `fidelity_score`, `utility_score`, `privacy_score` | Each dimension, from its categories with `ssd` |
| `hierarchy` | Every category and subcategory score |
| `<dimension>_score_raw` | The same before calibration |

A score is relative to the anchors. 1 means indistinguishable from an unseen real sample (fidelity and privacy) or as useful as real training data (utility). 0 means as bad as noise, as leaky as a copy, or as useless as a model without features.

### Things to check besides the scores

| Key | Look for |
|---|---|
| `calibration_warnings` | Metrics far below another real sample, even if the score is high |
| `<dimension>_not_applicable` | Metrics that did not apply, such as no holdout or no target |
| `<dimension>_failed_metrics`, `<dimension>_complete` | Metrics that failed: the dimension score is built from fewer metrics |
| `calibration_excluded` | Metrics whose anchors are within their noise on this table |
| `constraints` | Domain rules broken, with the share of rows and a 95 % interval |
| `artifacts["warnings"]` | Unreadable synthetic values, unknown config keys, the calibration size |

## Report files

`report.formats` takes `json`, `md` (or `markdown`). Files go to `report.output_dir`:

| File | Format | Content |
|---|---|---|
| `summary.json` | `json` | `scores` (all aggregates except the hierarchy), `metrics` (id, value, category, subcategory), `hierarchy_breakdown`, `constraints`, `data_schema` |
| `all_metrics.json` | `json` | The plan, every result with its full `details`, and the applied schema. With `include_artifacts: true` it also holds the run artifacts. |
| `summary.md` | `md` | A readable report. Per-metric details are included unless `include_details: false`. |
| `__runs__/run_<i>.json` | (multi-run) | One compact summary per run when `evaluation.n_runs > 1` |

```yaml
report:
  formats: ["json", "md"]
  output_dir: "reports/run_cardio"
  include_details: true      # default
  include_artifacts: false   # default
```

!!! note "Reports and privacy"
    Descriptive statistics in the reports suppress small cells. Categories with fewer than 5 rows are pooled as `__redacted__`, and at most 50 categories are kept verbatim, with the rest pooled as `__other__`. Change these limits with the environment variables `METIS_REDACT_MIN_COUNT` and `METIS_REDACT_TOP_K` (0 disables).

## Several runs

```yaml
evaluation:
  n_runs: 5      # seeds 42..46 with reproducibility.seed: 42
```

Every run uses its own seed for the subsampling and the models. The summary reports the mean of each metric over the runs and recomputes the aggregates from those means. It adds `multi_run_statistics` and the seeds used.
