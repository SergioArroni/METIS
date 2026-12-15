# Python SDK

```python
from metis import Evaluator, evaluate_from_config
```

Both names are loaded lazily from `metis.interface.sdk`, so `import metis` stays light.

## `evaluate_from_config`

```python
evaluate_from_config(config_path: str) -> RunSummary
```

Runs the full pipeline from a YAML file. It is the same as `metis evaluate`: files are loaded, calibration is discovered or run, and reports are written.

## `Evaluator`

```python
Evaluator(
    *,
    cache_reference: bool = True,
    max_cached_references: int = 4,
    strict_config: bool = False,
)
```

| Argument | Description |
|---|---|
| `cache_reference` | Reuse the preprocessed real table across `evaluate` calls with the same real table and `data` config. The preprocessing strips `id` columns and fits the caster on the real rows. The key is a content hash, so modifying the table in place invalidates it. Results are identical with and without the cache. |
| `max_cached_references` | Size of the LRU cache of references |
| `strict_config` | Raise a `ConfigError` on unknown config keys instead of warning |

### `run_from_config`

```python
ev.run_from_config(config_path: str) -> RunSummary
```

Same as `evaluate_from_config`.

### `evaluate`

```python
ev.evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    config: dict,
    seed: int | None = None,
    *,
    holdout: pd.DataFrame | None = None,
    utility_signal: dict | None = None,
) -> RunSummary
```

Evaluates DataFrames that are already loaded. No files are read, and no reports are written.

| Argument | Description |
|---|---|
| `real` | The real rows the generator was trained on |
| `synth` | The synthetic table |
| `config` | The same structure as the YAML. It needs `data.schema` (or `"auto"`) and a non-empty `metrics`. Paths under `data` are not used. |
| `seed` | `None` uses `evaluation.seed`, then `reproducibility.seed`, then 42 |
| `holdout` | Real rows the generator never saw. They are preprocessed exactly like `real` and handed to the metrics. |
| `utility_signal` | The result of `measure_utility_signal` for this real table |

!!! warning "Holdout"
    Without `holdout`, if any privacy metric ran, `evaluate` emits a `MissingHoldoutWarning` and adds the message to `summary.artifacts["warnings"]`. The eight dataset-based privacy metrics are then `not_applicable`.

!!! warning "Calibration"
    `evaluate` has no config path, so it does not run or discover the calibration cache. Set `config["calibration"]["bounds_file"]` to a bounds file (for example one written by `metis calibrate`) to get calibrated scores. Without it the scores are harmonized only.

### `measure_utility_signal`

```python
ev.measure_utility_signal(
    real: pd.DataFrame,
    config: dict,
    seed: int | None = None,
    *,
    holdout: pd.DataFrame | None = None,
    n_half_samples: int = 20,
) -> dict | None
```

This decides **once** whether `real` carries signal for the utility metrics. The rule is a TTR gain above 3·√2·σ, with σ estimated from `n_half_samples` half-samples instead of the five of a single evaluation. It also fixes the anchors of the utility scale. Pass the result to every `evaluate` of the same real table: they then train only the synthetic strategies and all follow the same decision. It returns `None` when the config has no target or nothing could be measured.

```python
ev = Evaluator()
signal = ev.measure_utility_signal(real, config, holdout=holdout)
for synth in candidates:
    summary = ev.evaluate(real, synth, config, holdout=holdout, utility_signal=signal)
    print(summary.aggregates["composite_score"])
```

A calibration bounds file already carries this decision. An explicit `utility_signal=` takes precedence over it.

### `clear_cache`

```python
ev.clear_cache() -> None
```

Forgets every cached reference.

## `RunSummary`

| Attribute | Content |
|---|---|
| `plan` | `EvalPlan`: `metric_ids` (after expanding shorthands), `seed`, `cv_splits` |
| `results` | List of `MetricResult` (`id`, `value`, `details`, `family`, `purpose_tags`, `status`) |
| `aggregates` | Scores and diagnostics (see below) |
| `artifacts` | `warnings`, `schema_applied`, `excluded_id_columns`, `seed`, row counts (`rows`, `rows_compared`, `rows_before_equalising`, `synth_cells_invalid`, `synth_rows_with_invalid`), `constraints`, `inferred_schema` (with `schema: auto`), provenance |

Main `aggregates` keys:

| Key | Content |
|---|---|
| `composite_score` | Composite (NaN if no dimension has a score) |
| `fidelity_score`, `utility_score`, `privacy_score` | Dimension scores |
| `<dimension>_score_raw` | Before calibration |
| `<dimension>_count` | Metrics of the dimension that ran |
| `<dimension>_not_applicable`, `<dimension>_failed_metrics`, `<dimension>_complete` | What did not enter |
| `hierarchy` | Category and subcategory scores |
| `calibration_method`, `calibrated_metrics`, `calibration_excluded`, `calibration_missing`, `calibration_errors`, `calibration_warnings`, `composite_score_calibrated` | Calibration (when bounds are used) |
| `composite_families`, `composite_weights` | Dimensions in the composite and their weights |
| `total_metrics`, `successful_metrics`, `not_applicable_metrics`, `failed_metrics` | Counts |

## Lower-level entry points

| Object | Module | Use |
|---|---|---|
| `Orchestrator` | `metis.application.orchestrator` | `run(path)`, `evaluate_dataframes(real, synth, config, seed, skip_reports=True, config_path=None, *, holdout, reference, utility_signal)`, `prepare_reference(real, config)` |
| `infer_schema`, `InferenceThresholds` | `metis.infrastructure.typing` | Schema inference |
| `CalibrationBounds`, `MetricCalibrator` | `metis.calibrate` | Load, inspect or compute bounds |
| `BenchmarkOrchestrator`, `BenchmarkReporter`, `GeneratorRegistry` | `metis.sota_models` | Benchmark |
| `register` | `metis.infrastructure.metrics.registry` | Register a metric |
| `validate`, `register_function` | `metis.infrastructure.constraints` | Domain rules |

Passing `config_path=` to `Orchestrator.evaluate_dataframes` enables calibration discovery from that YAML, as the benchmark does.
