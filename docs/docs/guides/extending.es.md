# Ampliar METIS

METIS está construido sobre registros. Puedes añadir una métrica, un generador, un formato de informe o una función de regla sin tocar el pipeline.

## Añadir una métrica

### 1. Elige una clase base

| Mide | Clase base | Módulo |
|---|---|---|
| Una columna numérica cada vez | `NumericColumnMetric` | `metis/infrastructure/metrics/fidelity/fidelity_base.py` |
| Una columna categórica cada vez | `CategoricalColumnMetric` | el mismo |
| Cualquier columna | `UniversalColumnMetric` | el mismo |
| Pares numérica–numérica | `NumNumPairMetric` | el mismo |
| Pares numérica–categórica | `NumCatPairMetric` | el mismo |
| Pares categórica–categórica | `CatCatPairMetric` | el mismo |
| Privacidad a partir de las tablas (con *holdout*) | `AttackMetric`, `SyntacticMetric`, `EmpiricalSimilarityMetric` (todas `DatasetPrivacyMetric`) | `metis/infrastructure/metrics/privacy/privacy_base.py` |
| Cualquier otra cosa | `MetricBase` (implementa `fit(real, synth, context)` y `compute() -> MetricResult`) | `metis/infrastructure/metrics/base.py` |

### 2. Escríbela y regístrala

Una métrica de fidelidad por columna solo necesita `name`, `is_distance` y `_compute_column`, las mismas tres cosas que define `fidelity.ks`:

```python
import pandas as pd
from scipy.stats import cramervonmises_2samp

from metis.infrastructure.metrics.registry import register
from metis.infrastructure.metrics.fidelity.fidelity_base import NumericColumnMetric


@register("fidelity.cvm")
class CramerVonMisesMetric(NumericColumnMetric):
    """Estadístico de Cramér–von Mises de dos muestras por columna numérica."""

    name: str = "cvm"
    is_distance: bool = True        # valor bruto menor = más cerca de los datos reales

    def _compute_column(self, real_col: pd.Series, synth_col: pd.Series) -> float:
        return float(cramervonmises_2samp(real_col.values, synth_col.values).statistic)
```

El decorador añade la clase al registro global en cuanto se importa el módulo. Para una métrica de fuera del paquete, importa su módulo antes de ejecutar la evaluación. Para una incorporada, impórtala también en `_register_default_metrics` (`metis/infrastructure/metrics/registry.py`).

### 3. Armonízala

Declara cómo se lleva el valor bruto a [0, 1] en `METRIC_NORMALIZATION_MAP` (`metis/shared/normalization.py`). Si es una distancia no acotada, añade una escala a `METRIC_NORMALIZATION_PARAMS`:

```python
from metis.shared.normalization import (
    METRIC_NORMALIZATION_MAP, METRIC_NORMALIZATION_PARAMS, NormalizationType,
)

METRIC_NORMALIZATION_MAP["fidelity.cvm"] = NormalizationType.UNBOUNDED_DISTANCE
METRIC_NORMALIZATION_PARAMS["fidelity.cvm"] = {"scale": 0.5}
```

!!! warning "Aviso"
    Una métrica que no está en el mapa se armoniza como **similitud** (`clip(x, 0, 1)`), así que una distancia se leería al revés. El mapa también entra en la clave de la caché de calibración, de modo que cambiarlo invalida las cotas guardadas.

### 4. Colócala en la taxonomía

Añade el id a una subcategoría en `metis/domain/taxonomy.py`. Las tablas de consulta de abreviaturas y pesos se construyen al importar el módulo, así que edita el código fuente. No basta con cambiar los diccionarios en tiempo de ejecución. Una métrica registrada que no está en la taxonomía se ejecuta igualmente. Se agrega en una categoría llamada `unknown` de su dimensión.

### 5. Úsala

```yaml
metrics:
  - "fidelity.cvm"
evaluation:
  metric_params:
    fidelity.cvm: {}          # argumentos del constructor, comprobados contra la firma
```

Las métricas de fidelidad y de privacidad se calibran automáticamente: la calibración mide las anclas de cada métrica de `metrics`. Una métrica cuyas anclas quedan dentro de su ruido se excluye con su motivo.

### Resultados y estados

Devuelve `MetricResult.not_applicable(metric_id, family, reason)` cuando la métrica no se aplica, por ejemplo cuando no hay ninguna columna de su tipo. Devuelve un valor NaN con `details["error"]` cuando falla. El agregador deja fuera los dos casos y los lista, en lugar de leer un 0.

## Añadir un generador { #add-a-generator }

Crea una subclase de `BaseGenerator` (`metis/sota_models/generators/base.py`) y regístrala:

```python
import numpy as np
import pandas as pd
from metis.sota_models import BaseGenerator, GeneratorRegistry


class ShuffleColumnsGenerator(BaseGenerator):
    """Muestrea cada columna por separado: conserva las marginales y rompe toda relación."""

    def __init__(self, name: str = "Shuffle", random_state: int | None = None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.random_state = random_state

    def fit(self, real_data, categorical_columns=None, ordinal_columns=None,
            continuous_columns=None) -> None:
        self._real = real_data.reset_index(drop=True)

    def generate(self, n_samples: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        n = len(self._real)
        # Índices de fila independientes por columna, para que no sobreviva ninguna relación entre columnas.
        return pd.DataFrame({
            c: self._real[c].to_numpy()[rng.integers(0, n, n_samples)]
            for c in self._real.columns
        })


GeneratorRegistry.register("shuffle", ShuffleColumnsGenerator)
```

El benchmark pasa al constructor `random_state=<seed>` y los `params` de la entrada del YAML. `fit` recibe la parte de entrenamiento con `categorical_columns`, `ordinal_columns` (un dict de columna → niveles) y `continuous_columns`.

```yaml
benchmark:
  generators:
    - name: "shuffle"
      params: {}
```

## Añadir un formato de informe

Un emisor de informes implementa `render(run_summary, report_spec)` y escribe en `report_spec.output_dir`:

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

## Añadir una función de regla

Las reglas `derived` calculan un valor esperado a partir de otras columnas. Registra tu propia función:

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

## Sustituir un paso del pipeline

`Orchestrator` recibe cada paso como argumento del constructor: `loader`, `preprocessor`, `validator`, `calibrator`, `evaluator`, `aggregator`, `reporter` y `metric_registry`. Cada uno debe cumplir el Protocol correspondiente de `metis/domain/contracts.py`.
