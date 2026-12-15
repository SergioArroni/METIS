# Calibration

A harmonized value says where a metric sits on its own absolute scale. It does not say whether that value is good *for this table*. On a small or noisy table, even another real sample scores well below 1. **Calibration** fixes the 0 and the 1 of every fidelity and privacy metric with two empirical references measured on the real table:

- **1**: what real rows the generator never saw would score;
- **0**: what a worthless table would score (noise for fidelity, a copy for privacy).

Calibration is **per metric only**, never per category or dimension. The code is in `metis/calibrate/core/bounds.py` and `metis/shared/anchors.py`.

## References

Each of the `n_iterations` iterations (default 10) splits the real table into three disjoint parts, **train / holdout / unseen**. Every evaluation in the iteration uses the same parts:

| Dimension | Upper reference (→ 1) | Lower reference (→ 0) |
|---|---|---|
| Fidelity | The unseen real part evaluated against the train part | Uniform noise evaluated against the train part |
| Privacy | The unseen real part evaluated against the train part | An exact copy of train rows evaluated against the train part |
| Utility | not calibrated | not calibrated |

Both references are measured **with the holdout given**, exactly as a synthetic table is evaluated. Without a holdout the copy and the noise both look private, and the bounds come out inverted.

**Split.** The default fractions are 60/20/20. The parts have `3m`, `m` and `m` rows, with `m = min(sample_size, 0.2·n)` and `sample_size = n · sample_percentage / 100`. Every reference is evaluated at size `m`, the size at which the benchmark evaluates its synthetic tables. The split is stratified by the target for classification tasks when every class has at least three rows. It is the same split function the benchmark uses (`metis/shared/splits.py`). The calibration seeds are `base_seed + 1000 + i`, so a calibration split never coincides with an evaluation seed.

## Anchors

For a metric with lower iterations `L` and upper iterations `U`:

```text
lower anchor l = mean(L) + z·sd(L)
upper anchor u = mean(U) − z·sd(U)          z = 1.645 (one-sided 95 %)
calibrated     = clip((s − l) / (u − l), 0, 1)
```

The anchors sit at the one-sided 95 % quantile of each reference, towards the other. If they sat at the means, an independent real sample would score below 1 half of the time, and the clip would pull its mean below 1. With quantile anchors, a table that cannot be told apart from an unseen real sample scores 1, and one that cannot be told apart from noise (or a copy) scores 0.

## Exclusion

A metric whose references cannot be told apart is **excluded** instead of amplifying noise:

```text
noise = sqrt(sd(L)² + sd(U)²)
excluded if  mean(U) − mean(L) < NOISE_MULTIPLE · noise      (NOISE_MULTIPLE = 5)
```

A metric is also excluded when the upper reference is not above the lower one, or when a reference has no finite value. An excluded metric is set aside as `not_applicable`. It is listed with its reason in the aggregate `calibration_excluded`, and it does not enter any score.

## Utility is not calibrated

Utility already has an absolute scale. 0 is a model without signal and 1 is a model as good as one trained on another real sample (see [Harmonization](harmonization.md#utility)). Calibration still does one thing for utility: it decides **once per real table** whether the target carries signal measurable at its size. It measures this with 4 splits × 5 half-samples and stores the decision (`utility_signal`) with the bounds. Every evaluation that uses those bounds follows that decision, instead of deciding again from its own five half-samples, which flip near the threshold.

## Per-metric warning

Averages can hide a defect that only one metric sees. After calibration, METIS compares each calibrated metric with its upper reference:

```text
z = (mean(U) − s) / max(sd(U), WARNING_SD_FLOOR)      WARNING_SD_FLOOR = 0.005
```

If `z ≥ WARNING_Z = 5`, the metric is listed in `aggregates["calibration_warnings"]` as `{metric_id: z}`, sorted from worst. `metis evaluate` prints:

```text
Warning: <metric id> is <z> sd below another real sample
```

The warning means that the metric is worse than real sampling noise explains. It **does not change any score**. The floor on the standard deviation prevents a metric whose real samples barely move from warning on rounding.

## Size warning

The anchors are measured on parts of size `m`, and metric values improve with the number of rows. If the evaluated tables are larger than `1.25 · m`, the run adds a warning: the calibrated scores are optimistic. In that case, evaluate tables of the calibration size, as the benchmark does, or read the uncalibrated `<dimension>_score_raw`.

## Cache

Bounds are cached as JSON in `calibration.cache_dir` (default `metis/calibrate/cache`, relative to the working directory). The file is named `bounds_<dataset>_calibration_<data>_<config>_<params>_<YYYYMMDD>.json`. A cached file is reused only if all of these match:

- **Data**: a fingerprint of the real table.
- **Config**: the metric list, `task_type`, `schema`, the harmonization map and, when set, `target`, `evaluation.metric_params`, `evaluation.ml_efficiency_config`, `aggregation.weights`, `aggregation.risk_aversion` and the split.
- **Parameters**: `n_iterations`, the sample size and `base_seed`.

`calibration.force: true` recalibrates regardless of the cache. `calibration.bounds_file` loads a given file and skips discovery.

!!! note "Bounds file format"
    METIS 2.0 writes format 3 (per-metric anchors at the quantiles). Format-2 files are rebuilt from their stored iterations when loaded. Files of the old family-level layout are rejected, so run the calibration again.

## Changing the split

If your evaluated tables were not split 60/20/20, set the fractions so that the references are built like them:

```yaml
benchmark:
  split: [0.34, 0.33, 0.33]
```

`benchmark.split` and `calibration.split` are the same decision. Each side reads its own key and falls back to the other.

!!! warning
    `calibration.split` is read, but it is missing from the list of known keys, so it triggers an `UnknownConfigKeyWarning`. `benchmark.split` sets both without a warning.
