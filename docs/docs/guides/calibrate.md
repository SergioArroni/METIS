# Calibrate

Calibration measures, once per real table, the two anchors of every fidelity and privacy metric. It also decides whether the target carries signal for utility. The method is in [Calibration](../concepts/calibration.md). This page is about running it.

## Run it

```bash
metis calibrate --config config.yaml
metis calibrate --config config.yaml --iterations 20     # override n_iterations
```

`python -m metis.calibrate --config config.yaml` does the same. The command:

1. reads `data.real` with its separator, strips `id` columns, and does not cast;
2. runs `n_iterations` upper and lower references for the metrics in `metrics` (fidelity and privacy only);
3. probes the utility signal when there is a `data.target`;
4. caches the bounds as JSON and prints a summary, one line per metric with its anchors, and `ok` or the reason it was excluded.

`data.synthetic` must be present in the file, but it may be `"None"`. The synthetic table is not used.

## Configuration

```yaml
calibration:
  n_iterations: 10          # iterations per reference (default 10)
  sample_percentage: 100.0  # share of the real table used to size the parts (default 100)
  base_seed: 42             # default: reproducibility.seed, then 42
  n_jobs: 1
  force: false              # true: ignore the cache and recalibrate
  cache_dir: "metis/calibrate/cache"
  # bounds_file: "path/to/bounds.json"   # load these bounds, skip the cache
  # enabled: false                       # evaluate without calibration
```

| Key | Default | Effect |
|---|---|---|
| `n_iterations` | 10 | Iterations per reference. More iterations give a steadier estimate of each reference's mean and spread, at a linear cost. |
| `sample_percentage` | 100.0 | Caps the size `m` of the unseen part at `n · pct / 100` (it is also capped at `0.2·n`) |
| `base_seed` | `reproducibility.seed` | Calibration splits use `base_seed + 1000 + i` |
| `force` | `false` | Recalibrate even if a valid cache exists |
| `cache_dir` | `metis/calibrate/cache` | Where bounds are cached |
| `bounds_file` | none | Load a specific bounds file. The cache is not consulted. |
| `enabled` | (on when the section exists) | `false` skips calibration |
| `mode` | none | `default` also skips calibration |

## When `evaluate` calibrates

`metis evaluate` calibrates by itself when the config has a non-empty `calibration` section. It first looks for a valid cached file and only computes new bounds if none matches. Running `metis calibrate` first is a way to see the anchors, and the exclusions, before evaluating.

The cache is invalidated by a change in:

- the real table;
- the metric list, `schema`, `task_type`, `target`, `evaluation.metric_params`, `evaluation.ml_efficiency_config`, `aggregation.weights`, `aggregation.risk_aversion` or the split;
- `n_iterations`, the sample size or the base seed.

## From Python

`Evaluator.evaluate` cannot discover the cache, because it has no config path. Point it at the file:

```python
config["calibration"] = {"bounds_file": "metis/calibrate/cache/bounds_<dataset>_calibration_<key>_<YYYYMMDD>.json"}
summary = Evaluator().evaluate(real, synth, config, holdout=holdout)
```

Or use the calibrator directly:

```python
from metis.calibrate import CalibrationBounds

bounds = CalibrationBounds.load("path/to/bounds.json")
bounds.get_bounds("fidelity.ks")          # (lower, upper)
bounds.is_calibratable("privacy.dcr")     # False if excluded
bounds.exclusion_reason("privacy.dcr")
print(bounds.get_summary())
```

## Reading the summary

```text
FIDELITY:
  fidelity.ks: [<lower> ± <sd>, <upper> ± <sd>] ok
  fidelity.kl: [...] excluded: range < 5×noise (range ..., noise ...)
PRIVACY:
  privacy.mia: [...] ok
UTILITY SIGNAL: applicable (TTR gain ..., threshold ..., 20 half-samples)
```

| Reason | What it means | What to do |
|---|---|---|
| `range < 5×noise` | The metric cannot tell noise or a copy from real data at this size | Accept the exclusion, or calibrate on a larger real table |
| `upper reference not above the lower one` | The metric does not separate the references on this table | Nothing: it is set aside |
| `a reference has no finite value` | The metric did not apply in the references, for example no column of its type | Nothing |
| `UTILITY SIGNAL: not applicable` | The features do not predict the target beyond sampling noise at this size | Utility is `not_applicable` for this table |

!!! tip "Size"
    The anchors are measured on parts of `m` rows (20 % of the real table by default). Evaluate synthetic tables of a similar size. If the compared tables are more than 1.25 × `m`, the run warns that the calibrated scores are optimistic.
