# Configuration

A METIS run is described by one YAML file. The same file drives `metis evaluate`, `metis calibrate` and the benchmark. This page walks through a complete file based on `metis/configs/config_cardio.yaml`. Every key is listed in the [YAML reference](../reference/configuration.md).

```yaml
# ── 1. Data ─────────────────────────────────────────────────────────────
data:
  real: "data/real/cardio_train.csv"     # rows the generator was trained on
  synthetic: "data/synth/cardio_ctgan.csv"
  holdout: "data/real/cardio_holdout.csv" # real rows the generator never saw
  target: "cardio"
  task_type: "classification"            # or "regression"
  real_separator: ","
  synth_separator: ","

  schema:
    age: continuous
    gender: nominal
    height: {type: discrete, step: 1}
    weight: continuous
    ap_hi: {type: discrete, step: 1}
    ap_lo: {type: discrete, step: 1}
    cholesterol: {type: ordinal, levels: [1, 2, 3]}
    gluc: {type: ordinal, levels: [1, 2, 3]}
    smoke: nominal
    alco: nominal
    active: nominal
    cardio: nominal

  constraints:                           # domain rules, reported apart
    tolerance: 0.0
    rules:
      - compare: {left: ap_lo, op: "<=", right: ap_hi}
      - range: {column: weight, low: 20, high: 250}

# ── 2. Metrics ──────────────────────────────────────────────────────────
metrics:
  - "fidelity.global"
  - "fidelity.marginal.tails"
  - "fidelity.marginal.scales"
  - "fidelity.marginal.coverage"
  - "fidelity.conditional"
  - "utility.tstr"
  - "utility.log_loss"
  - "privacy.dataset_based.attacks"
  - "privacy.dataset_based.syntactic"
  - "privacy.dataset_based.empirical_similarity"

# ── 3. Reproducibility ─────────────────────────────────────────────────
reproducibility:
  seed: 42

# ── 4. Calibration ─────────────────────────────────────────────────────
calibration:
  n_iterations: 10
  sample_percentage: 100.0
  n_jobs: 1

# ── 5. Evaluation ──────────────────────────────────────────────────────
evaluation:
  n_runs: 1

# ── 6. Aggregation (optional) ──────────────────────────────────────────
aggregation:
  risk_aversion: 3
  weights:
    utility: 2              # utility counts twice in the composite

# ── 7. Reports ─────────────────────────────────────────────────────────
report:
  formats: ["json", "md"]
  output_dir: "reports/run_cardio"
```

## Sections

| Section | Required | What it controls |
|---|---|---|
| `data` | yes | Paths, separators, target, schema, domain rules. `real` and `synthetic` must be present. For `metis calibrate` and the benchmark, `synthetic` may be `"None"`. |
| `metrics` | yes | Metric ids or taxonomy shorthands |
| `reproducibility` | no | `seed` (default 42) |
| `calibration` | no | Turns calibration on. Without this section, scores are harmonized but not calibrated. |
| `evaluation` | no | Runs, seed override, utility options, per-metric parameters |
| `aggregation` | no | Risk aversion λ and node weights |
| `report` | no | Formats and output directory. Without it, no report is written (multi-run still saves its per-run files). |
| `benchmark` | no | Generators to compare (see [Benchmark](../guides/benchmark.md)) |

METIS warns about keys it does not read, such as a misspelt `calibraton`. The warning is an `UnknownConfigKeyWarning`. With `Evaluator(strict_config=True)` it is an error instead.

## Selecting metrics

Each entry of `metrics` is either a metric id (`fidelity.ks`) or a shorthand that expands to every metric under a taxonomy node:

| Entry | Expands to |
|---|---|
| `fidelity` | Every fidelity metric |
| `fidelity.marginal` | The 18 metrics of `tails`, `scales` and `coverage` |
| `fidelity.marginal.tails` | The 7 tail metrics |
| `fidelity.ks` | Just that metric |

An unknown id stops the run with a `ConfigError`.

!!! note "Why the example configs use only `utility.tstr` and `utility.log_loss`"
    The configs in `metis/configs/` measure utility as a substitute for real training data, which is what TSTR measures. TTS, TRTS and TTRS measure other things. TTS and TRTS measure how learnable the synthetic table is on its own. TTRS mixes real and synthetic training rows, so a useless synthetic table still scores high. `utility.log_loss` scores the same TSTR models by their log-loss: a model trained on noisy labels can still rank the real rows well, but it is not sure of them.

!!! warning "The `privacy` shorthand"
    `privacy` also expands to `privacy.differential_privacy`. That metric needs a declared ε (`evaluation.metric_params`) or a generator that reports one. Without either, its value is NaN with an error. The example configs therefore list the three `privacy.dataset_based.*` subcategories.

## Per-metric parameters

Constructor arguments of any metric go in `evaluation.metric_params`. They are checked against the metric's signature, and an unknown argument makes that metric fail with a clear error:

```yaml
evaluation:
  metric_params:
    privacy.k_anonymity: {quasi_identifiers: [age, gender, height], target_k: 5}
    privacy.inference_attack: {sensitive_columns: [cardio]}
    privacy.differential_privacy: {epsilon: 1.0}
```

## Migrating a METIS 1.x config

METIS 2.0 rejects the old column types and the `ranges` key with an explicit error:

| 1.x | METIS 2.0 |
|---|---|
| `categorical`, `boolean`, `text`, `code_numeric` | `nominal` |
| `datetime` | `continuous` with `datetime: true` |
| `geospatial` | `continuous` |
| `discrete` with `ranges` | `discrete` with `levels` (closed list) or `step` (lattice) |
| ordered categories | `ordinal` with `levels`, first to last |

`calibration.tune_aggregators` is still accepted, but it is ignored with a `DeprecationWarning`. The aggregation operators are fixed in METIS 2.0. Calibration files of the old family-level layout are rejected, so run the calibration again.
