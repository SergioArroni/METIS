# Configuration reference (YAML)

Every key METIS 2.0 reads, by section. The list of known keys is `KNOWN_CONFIG_KEYS` in `metis/infrastructure/runtime/config.py`. Any other key in these sections produces an `UnknownConfigKeyWarning`, or an error with `Evaluator(strict_config=True)`. `metrics` and `benchmark` are free-form below their top level.

The string `"None"` is read as no value wherever a path or separator is optional.

## `data` (required)

| Key | Type | Default | Description |
|---|---|---|---|
| `real` | path | **required** | Real table: the rows the generator was trained on. CSV, or Parquet by extension (`.parquet`, `.pq`). |
| `synthetic` | path | **required key** | Synthetic table. It may be `"None"` for `metis calibrate` and the benchmark. `metis evaluate` needs a real path. |
| `holdout` | path | none | Real rows the generator never saw. **Required for the dataset-based privacy metrics.** |
| `target` | str | none | Target column. Required for utility, and the default sensitive column for several privacy metrics. |
| `task_type` | str | inferred | `classification` or `regression` |
| `schema` | mapping or `auto` | **required** | `{column: type}`. See [Types and schema](../concepts/types-and-schema.md). `auto` infers the types at run time. |
| `constraints` | mapping | none | Domain rules. See [`data.constraints`](#dataconstraints). |
| `separator` | str | `,` | CSV separator for every table |
| `real_separator` | str | `separator` | Separator of `real` |
| `synth_separator` | str | `separator` | Separator of `synthetic` |
| `holdout_separator` | str | `real_separator`, then `separator` | Separator of `holdout` |
| `dtypes` | mapping | `{}` | Accepted and stored in the dataset spec. The built-in steps do not use it. |

### Column types

```yaml
schema:
  col_a: nominal
  col_b: {type: ordinal, levels: [low, mid, high]}      # levels required
  col_c: continuous
  col_d: {type: continuous, datetime: true}             # seconds
  col_e: {type: discrete, levels: [0, 1, 2, 3]}         # closed set
  col_f: {type: discrete, step: 0.5}                    # lattice
  col_g: discrete                                       # domain = real values when few
  col_h: id                                             # excluded
```

`categorical`, `boolean`, `text`, `code_numeric`, `datetime`, `geospatial` and the key `ranges` raise an error naming their replacement.

### `data.constraints`

| Key | Type | Default | Description |
|---|---|---|---|
| `missing` | str | `not_applicable` | `not_applicable`, `violates` or `any_category` |
| `tolerance` | float in [0, 1) | `0.0` | Largest violation share reported as `ok` |
| `from_schema` | bool | `true` | Derive rules from `levels` and `step` in the schema |
| `rules` | list | `[]` | One-key mappings: `range`, `allowed`, `grid`, `compare`, `linear`, `derived`, `present`, `absent`, `conditional` |
| `domains` | mapping | `{}` | Per condition column, the values a missing condition may stand for (`any_category`) |

See [Domain rules](../concepts/domain-rules.md) for the fields of each rule.

## `metrics` (required)

A non-empty list of metric ids (`fidelity.ks`) or taxonomy shorthands (`fidelity`, `fidelity.marginal`, `fidelity.marginal.tails`). Unknown ids raise a `ConfigError`. `evaluation.metric_ids` is the 1.x location and is still read when `metrics` is absent. See [Metrics](metrics.md).

## `reproducibility`

| Key | Default | Description |
|---|---|---|
| `seed` | 42 | Base seed of the evaluation, the calibration and the benchmark |

## `evaluation`

| Key | Default | Description |
|---|---|---|
| `n_runs` | 1 | Number of runs with seeds `seed`, `seed+1`, … The summary averages the metrics over the runs. |
| `seed` | `reproducibility.seed` | Overrides the evaluation seed |
| `metric_params` | `{}` | `{metric_id: {argument: value}}`, checked against each constructor |
| `ml_efficiency_config` | `{}` | Utility options: `strategies`, `n_splits`, `n_runs`, `thread_count`, `cache_ttr` (see [Metrics](metrics.md#utility)) |
| `cv_splits` | 3 | Recorded in the plan and the reports. The built-in metrics do not use it. |
| `metric_ids` | none | Legacy location of the metric list |

## `calibration`

Calibration is on when this section exists and is not empty. See [Calibration](../concepts/calibration.md).

| Key | Default | Description |
|---|---|---|
| `n_iterations` | 10 | Iterations per reference |
| `sample_percentage` | 100.0 | Share of the real table that bounds the size of the parts |
| `base_seed` | `reproducibility.seed` | Calibration seeds are `base_seed + 1000 + i` |
| `n_jobs` | 1 | Accepted for compatibility. The iterations run sequentially. |
| `force` | `false` | Ignore the cache and recalibrate |
| `cache_dir` | `metis/calibrate/cache` | Where bounds are cached |
| `bounds_file` | none | Load this bounds file and skip the cache |
| `enabled` | on | `false` disables calibration |
| `mode` | none | `default` disables calibration |
| `aggregators_file` | none | Legacy: a METIS 1.x tuned-aggregator file, which overrides the fixed operators |
| `tune_aggregators` | `false` | Legacy: accepted and ignored, with a `DeprecationWarning` when `true` |

!!! warning "`calibration.split`"
    The calibration also reads `calibration.split`, three fractions train / holdout / unseen. That key is not in the known-key list, so it warns. Prefer `benchmark.split`, which sets the same fractions for both.

## `aggregation`

| Key | Default | Description |
|---|---|---|
| `risk_aversion` | 3 | λ of the `ssd` operator at L3 and L4. It must be a positive number. |
| `weights` | all 1 | `{node: weight}` over any taxonomy node, relative to its siblings. 0 excludes the node. |

Weight keys are a dimension (`utility`), a category (`fidelity.marginal`), a subcategory (`fidelity.marginal.tails`), or a metric (`fidelity.ks` or `fidelity.marginal.tails.ks`). See [Aggregation](../concepts/aggregation.md#weights).

## `report`

Without this section no report is written. With `evaluation.n_runs > 1` the per-run files still go to `reports/evaluation_run/__runs__/`. If the section is present, `formats` and `output_dir` are required.

| Key | Default | Description |
|---|---|---|
| `formats` | **required** | Any of `json`, `md`, `markdown`, or a registered custom format |
| `output_dir` | **required** | Directory for `summary.json`, `all_metrics.json`, `summary.md` |
| `include_details` | `true` | Per-metric details in `summary.md` |
| `include_artifacts` | `false` | Run artifacts in `all_metrics.json` |

## `benchmark`

Read only by `BenchmarkOrchestrator`. See [Benchmark](../guides/benchmark.md).

| Key | Default | Description |
|---|---|---|
| `generators` | **required** | List of `{name: <registry key>, params: {...}}` |
| `output_dir` | **required** | Directory for `benchmark_results.json` and the synthetic tables |
| `enabled` | `true` | `false` makes `run_benchmark` raise |
| `n_runs` | 3 | Number of seeds |
| `sample_ratio` | 1.0 | Synthetic rows per unseen real row |
| `persist_artifacts` | `true` | Keep the synthetic CSVs under `output_dir/synthetic_artifacts/` |
| `split` | `[0.6, 0.2, 0.2]` | Train / holdout / unseen fractions, also used by the calibration |
| `statistical_test` | none | `{method, alpha}`. Stored with the settings. Pass them to `BenchmarkReporter.generate_reports`. |
