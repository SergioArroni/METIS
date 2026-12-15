# Inicio rápido

Esta página va de un CSV real y un CSV sintético a un informe con notas. Los ejemplos usan la tabla Cardiovascular Disease de `metis/configs/config_cardio.yaml`.

Necesitas tres tablas con las mismas columnas:

| Tabla | Qué es |
|---|---|
| `train.csv` | Las filas reales con las que se entrenó el generador |
| `synth.csv` | Las filas sintéticas que se van a evaluar |
| `holdout.csv` | Filas reales de la misma población que el generador **nunca vio** |

!!! tip "Consejo"
    Si entrenas tú el generador, aparta el *holdout* antes de entrenar. METIS hace una partición 60/20/20 (train / holdout / unseen) en su benchmark y en su calibración. Un holdout de tamaño parecido funciona bien.

!!! note "Tamaño de las tablas"
    Las anclas de calibración se miden sobre partes del 20 % de la tabla real. Si las tablas comparadas superan 1,25 × ese tamaño (por ejemplo, una tabla sintética tan grande como `train.csv`), la ejecución avisa de que las notas calibradas son optimistas. Las tablas sintéticas de un tamaño parecido al del holdout lo evitan.

## 1. Instalar

```bash
pip install metis-val
```

## 2. Hacer un borrador del esquema

```bash
metis infer-schema data/real/train.csv > schema.yaml
```

METIS lee el CSV y propone un tipo para cada columna. Escribe los motivos y las dudas como comentarios YAML:

```yaml
schema:
  # <column>: <por qué recibió ese tipo y cualquier duda>
  <column>: {type: continuous}
  # <column>: <...>
  <column>: {type: nominal}
  <column>: {type: discrete, step: 1.0}
  ...
```

Revísalo. La inferencia nunca propone `ordinal`, porque el orden de los niveles no se puede leer en los valores. Declara tú los ordinales. Consulta [Tipos y esquema](../concepts/types-and-schema.md).

## 3. Escribir la configuración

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

## 4. Calibrar

```bash
metis calibrate --config config.yaml
```

METIS mide dos anclas para cada métrica de fidelidad y privacidad sobre la tabla real y las guarda en caché. También decide una sola vez si el target tiene señal para la utilidad. Ejecutarlo antes de `evaluate` es opcional, porque `evaluate` calibra en la primera ejecución cuando la configuración tiene una sección `calibration`. Ejecutarlo por separado te permite revisar antes las anclas. Consulta [Calibrar](../guides/calibrate.md).

## 5. Evaluar

```bash
metis evaluate --config config.yaml
```

```text
Evaluation complete — composite score: <composite>
Warning: <metric id> is <z> sd below another real sample
```

Una línea de aviso solo aparece para las métricas que figuran en `calibration_warnings` (consulta [Calibración](../concepts/calibration.md#per-metric-warning)). Los informes van a `reports/cardio/`: `summary.json`, `all_metrics.json` y `summary.md`. Consulta [Evaluar](../guides/evaluate.md) para saber cómo leerlos.

## 6. Lo mismo desde Python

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
    # Cotas guardadas en caché por `metis calibrate` (su log indica el fichero).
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

!!! warning "Calibración desde Python"
    `Evaluator.evaluate` no recibe la ruta de un fichero de configuración, así que no puede ejecutar ni encontrar por sí mismo la calibración en caché. Usa `calibration.bounds_file` cuando se lo das. Sin él, las notas están armonizadas pero **no calibradas**. Consulta [SDK de Python](../reference/sdk.md).

!!! warning "Holdout"
    Sin `holdout=`, `Evaluator.evaluate` lanza un `MissingHoldoutWarning`, y las ocho métricas de privacidad basadas en el dataset devuelven `not_applicable`.
