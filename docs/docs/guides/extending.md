# Extending METIS

METIS is built around registries. You can add a metric, a generator, a report format or a rule function without touching the pipeline.

## Add a metric

### 1. Pick a base class

| Measures | Base class | Module |
|---|---|---|
| One numeric column at a time | `NumericColumnMetric` | `metis/infrastructure/metrics/fidelity/fidelity_base.py` |
| One categorical column at a time | `CategoricalColumnMetric` | same |
| Any column | `UniversalColumnMetric` | same |
| Numeric–numeric pairs | `NumNumPairMetric` | same |
| Numeric–categorical pairs | `NumCatPairMetric` | same |
| Categorical–categorical pairs | `CatCatPairMetric` | same |
| Privacy from the tables (with holdout) | `AttackMetric`, `SyntacticMetric`, `EmpiricalSimilarityMetric` (all `DatasetPrivacyMetric`) | `metis/infrastructure/metrics/privacy/privacy_base.py` |
| Anything else | `MetricBase` (implement `fit(real, synth, context)` and `compute() -> MetricResult`) | `metis/infrastructure/metrics/base.py` |

### 2. Write and register it

A per-column fidelity metric only needs `name`, `is_distance` and `_compute_column`, the same three things `fidelity.ks` defines:

```python
import pandas as pd
from scipy.stats import cramervonmises_2samp

from metis.infrastructure.metrics.registry import register
from metis.infrastructure.metrics.fidelity.fidelity_base import NumericColumnMetric


@register("fidelity.cvm")
class CramerVonMisesMetric(NumericColumnMetric):
    """Cramér–von Mises two-sample statistic per numeric column."""

    name: str = "cvm"
    is_distance: bool = True        # lower raw value = closer to the real data

    def _compute_column(self, real_col: pd.Series, synth_col: pd.Series) -> float:
        return float(cramervonmises_2samp(real_col.values, synth_col.values).statistic)
```

The decorator adds the class to the global registry as soon as the module is imported. For a metric outside the package, import its module before running the evaluation. For a built-in one, also import it in `_register_default_metrics` (`metis/infrastructure/metrics/registry.py`).

### 3. Harmonize it

Declare how the raw value maps to [0, 1] in `METRIC_NORMALIZATION_MAP` (`metis/shared/normalization.py`). Add a scale to `METRIC_NORMALIZATION_PARAMS` if it is an unbounded distance:

```python
from metis.shared.normalization import (
    METRIC_NORMALIZATION_MAP, METRIC_NORMALIZATION_PARAMS, NormalizationType,
)

METRIC_NORMALIZATION_MAP["fidelity.cvm"] = NormalizationType.UNBOUNDED_DISTANCE
METRIC_NORMALIZATION_PARAMS["fidelity.cvm"] = {"scale": 0.5}
```

!!! warning
    A metric missing from the map is harmonized as a **similarity** (`clip(x, 0, 1)`), so a distance would be read backwards. The map also enters the calibration cache key, so changing it invalidates cached bounds.

### 4. Place it in the taxonomy

Add the id to a subcategory in `metis/domain/taxonomy.py`. The lookup tables for shorthands and weights are built when the module is imported, so edit the source. Changing the dicts at run time is not enough. A registered metric that is not in the taxonomy still runs. It is aggregated in a category named `unknown` of its dimension.

### 5. Use it

```yaml
metrics:
  - "fidelity.cvm"
evaluation:
  metric_params:
    fidelity.cvm: {}          # constructor arguments, checked against the signature
```

Fidelity and privacy metrics are calibrated automatically: the calibration measures anchors for every metric in `metrics`. A metric whose anchors are within its noise is excluded with its reason.

### Results and statuses

Return `MetricResult.not_applicable(metric_id, family, reason)` when the metric does not apply, for example when there is no column of its type. Return a NaN value with `details["error"]` when it fails. The aggregator leaves both out and lists them, instead of reading a 0.

## Add a generator

Subclass `BaseGenerator` (`metis/sota_models/generators/base.py`) and register it:

```python
import numpy as np
import pandas as pd
from metis.sota_models import BaseGenerator, GeneratorRegistry


class ShuffleColumnsGenerator(BaseGenerator):
    """Samples each column independently: keeps marginals, breaks every relation."""

    def __init__(self, name: str = "Shuffle", random_state: int | None = None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.random_state = random_state

    def fit(self, real_data, categorical_columns=None, ordinal_columns=None,
            continuous_columns=None) -> None:
        self._real = real_data.reset_index(drop=True)

    def generate(self, n_samples: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        n = len(self._real)
        # Independent row indices per column, so no relation between columns survives.
        return pd.DataFrame({
            c: self._real[c].to_numpy()[rng.integers(0, n, n_samples)]
            for c in self._real.columns
        })


GeneratorRegistry.register("shuffle", ShuffleColumnsGenerator)
```

The benchmark passes `random_state=<seed>` plus the `params` of the YAML entry to the constructor. `fit` receives the training part with `categorical_columns`, `ordinal_columns` (a dict of column → levels) and `continuous_columns`.

```yaml
benchmark:
  generators:
    - name: "shuffle"
      params: {}
```

## Add a report format

A reporter implements `render(run_summary, report_spec)` and writes into `report_spec.output_dir`:

```python
import json
from pathlib import Path
from metis.infrastructure.reporting.registry import register_reporter


class ScoresOnlyReporter:
    def render(self, run_summary, report_spec) -> None:
        keys = ("composite_score", "fidelity_score", "utility_score", "privacy_score")
        scores = {k: run_summary.aggregates.get(k) for k in keys}
        Path(report_spec.output_dir, "scores.json").write_text(json.dumps(scores, indent=2))


register_reporter("scores", ScoresOnlyReporter)
```

```yaml
report:
  formats: ["json", "scores"]
  output_dir: "reports/run"
```

## Add a rule function

`derived` rules compute an expected value from other columns. Register your own function:

```python
import numpy as np
from metis.infrastructure.constraints import register_function

register_function("bmi", lambda weight, height_m: weight / np.square(height_m))
```

```yaml
data:
  constraints:
    rules:
      - derived: {column: bmi, inputs: [weight, height_m], function: bmi, rtol: 0.01}
```

## Replace a pipeline step

`Orchestrator` takes every step as a constructor argument: `loader`, `preprocessor`, `validator`, `calibrator`, `evaluator`, `aggregator`, `reporter` and `metric_registry`. Each must satisfy the matching Protocol in `metis/domain/contracts.py`.
