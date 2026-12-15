# Quickstart

This page goes from a real CSV and a synthetic CSV to a scored report. The examples use the Cardiovascular Disease table of `metis/configs/config_cardio.yaml`.

You need three tables with the same columns:

| Table | What it is |
|---|---|
| `train.csv` | The real rows the generator was trained on |
| `synth.csv` | The synthetic rows to evaluate |
| `holdout.csv` | Real rows from the same population that the generator **never saw** |

!!! tip
    If you train the generator yourself, set the holdout apart before training. METIS splits 60/20/20 (train / holdout / unseen) in its benchmark and calibration. A holdout of a similar size works well.

!!! note "Table sizes"
    The calibration anchors are measured on parts of 20 % of the real table. If the compared tables are larger than 1.25 × that size (a synthetic table as large as `train.csv`, for instance), the run warns that the calibrated scores are optimistic. Synthetic tables of about the holdout's size avoid it.

## 1. Install

```bash
pip install metis-val
```

## 2. Draft the schema

```bash
metis infer-schema data/real/train.csv > schema.yaml
```

METIS reads the CSV and proposes a type for every column. It writes the reasons and any doubts as YAML comments:

```yaml
schema:
  # <column>: <why it was typed so, and any doubt>
  <column>: {type: continuous}
  # <column>: <...>
  <column>: {type: nominal}
  <column>: {type: discrete, step: 1.0}
  ...
```

Review it. The inference never proposes `ordinal`, because the order of the levels cannot be read from the values. Declare ordinals yourself. See [Types and schema](../concepts/types-and-schema.md).

## 3. Write the config

```yaml title="config.yaml"
data:
  real: "data/real/train.csv"
  synthetic: "data/synth/synth.csv"
  holdout: "data/real/holdout.csv"
  target: "cardio"
  task_type: "classification"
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
  constraints:
    rules:
      - compare: {left: ap_lo, op: "<=", right: ap_hi}

metrics:
  - "fidelity.global"
  - "fidelity.marginal"
  - "fidelity.conditional"
  - "utility.tstr"
  - "utility.log_loss"
  - "privacy.dataset_based"

reproducibility:
  seed: 42

calibration:
  n_iterations: 10

report:
  formats: ["json", "md"]
  output_dir: "reports/cardio"
```

## 4. Calibrate

```bash
metis calibrate --config config.yaml
```

METIS measures two anchors for every fidelity and privacy metric on the real table and caches them. It also decides once whether the target carries signal for utility. Running it before `evaluate` is optional, because `evaluate` calibrates on the first run when the config has a `calibration` section. Running it separately lets you check the anchors first. See [Calibrate](../guides/calibrate.md).

## 5. Evaluate

```bash
metis evaluate --config config.yaml
```

```text
Evaluation complete — composite score: <composite>
Warning: <metric id> is <z> sd below another real sample
```

A warning line appears only for metrics listed in `calibration_warnings` (see [Calibration](../concepts/calibration.md#per-metric-warning)). The reports go to `reports/cardio/`: `summary.json`, `all_metrics.json` and `summary.md`. See [Evaluate](../guides/evaluate.md) for how to read them.

## 6. The same from Python

```python
import pandas as pd
from metis import Evaluator

real = pd.read_csv("data/real/train.csv")
synth = pd.read_csv("data/synth/synth.csv")
holdout = pd.read_csv("data/real/holdout.csv")

config = {
    "data": {
        "target": "cardio",
        "task_type": "classification",
        "schema": {
            "age": "continuous",
            "gender": "nominal",
            "height": {"type": "discrete", "step": 1},
            "weight": "continuous",
            "ap_hi": {"type": "discrete", "step": 1},
            "ap_lo": {"type": "discrete", "step": 1},
            "cholesterol": {"type": "ordinal", "levels": [1, 2, 3]},
            "gluc": {"type": "ordinal", "levels": [1, 2, 3]},
            "smoke": "nominal",
            "alco": "nominal",
            "active": "nominal",
            "cardio": "nominal",
        },
    },
    "metrics": ["fidelity", "utility.tstr", "utility.log_loss", "privacy.dataset_based"],
    # Bounds cached by `metis calibrate` (its log names the file).
    "calibration": {
        "bounds_file": "metis/calibrate/cache/bounds_train_calibration_<key>_<YYYYMMDD>.json"
    },
}

ev = Evaluator()
summary = ev.evaluate(real, synth, config, holdout=holdout)

print(summary.aggregates["composite_score"])
print(summary.aggregates["fidelity_score"], summary.aggregates["privacy_score"])
print(summary.aggregates.get("calibration_warnings", {}))
```

!!! warning "Calibration from Python"
    `Evaluator.evaluate` has no config file path, so it cannot run or discover the cached calibration by itself. It uses `calibration.bounds_file` when you give one. Without it, the scores are harmonized but **not calibrated**. See [Python SDK](../reference/sdk.md).

!!! warning "Holdout"
    Without `holdout=`, `Evaluator.evaluate` raises a `MissingHoldoutWarning`, and the eight dataset-based privacy metrics come back as `not_applicable`.
