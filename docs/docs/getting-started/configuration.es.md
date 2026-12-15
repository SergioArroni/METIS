# Configuración

Una ejecución de METIS se describe en un único fichero YAML. El mismo fichero sirve para `metis evaluate`, `metis calibrate` y el benchmark. Esta página recorre un fichero completo tomado de `metis/configs/config_cardio.yaml`. Todas las claves están en la [referencia YAML](../reference/configuration.md).

```yaml
# ── 1. Datos ────────────────────────────────────────────────────────────
data:
  real: "data/real/cardio_train.csv"     # filas con las que se entrenó el generador
  synthetic: "data/synth/cardio_ctgan.csv"
  holdout: "data/real/cardio_holdout.csv" # filas reales que el generador nunca vio
  target: "cardio"
  task_type: "classification"            # o "regression"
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

  constraints:                           # reglas de dominio, se informan aparte
    tolerance: 0.0
    rules:
      - compare: {left: ap_lo, op: "<=", right: ap_hi}
      - range: {column: weight, low: 20, high: 250}

# ── 2. Métricas ─────────────────────────────────────────────────────────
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

# ── 3. Reproducibilidad ────────────────────────────────────────────────
reproducibility:
  seed: 42

# ── 4. Calibración ─────────────────────────────────────────────────────
calibration:
  n_iterations: 10
  sample_percentage: 100.0
  n_jobs: 1

# ── 5. Evaluación ──────────────────────────────────────────────────────
evaluation:
  n_runs: 1

# ── 6. Agregación (opcional) ───────────────────────────────────────────
aggregation:
  risk_aversion: 3
  weights:
    utility: 2              # la utilidad cuenta el doble en la nota compuesta

# ── 7. Informes ────────────────────────────────────────────────────────
report:
  formats: ["json", "md"]
  output_dir: "reports/run_cardio"
```

## Secciones

| Sección | Obligatoria | Qué controla |
|---|---|---|
| `data` | sí | Rutas, separadores, target, esquema, reglas de dominio. `real` y `synthetic` deben estar presentes. Para `metis calibrate` y el benchmark, `synthetic` puede ser `"None"`. |
| `metrics` | sí | Ids de métricas o abreviaturas de la taxonomía |
| `reproducibility` | no | `seed` (por defecto 42) |
| `calibration` | no | Activa la calibración. Sin esta sección, las notas están armonizadas pero no calibradas. |
| `evaluation` | no | Ejecuciones, semilla propia, opciones de utilidad, parámetros por métrica |
| `aggregation` | no | Aversión al riesgo λ y pesos de los nodos |
| `report` | no | Formatos y directorio de salida. Sin ella no se escribe ningún informe (las ejecuciones múltiples siguen guardando sus ficheros por ejecución). |
| `benchmark` | no | Generadores que se comparan (consulta [Benchmark](../guides/benchmark.md)) |

METIS avisa de las claves que no lee, como una `calibraton` mal escrita. El aviso es un `UnknownConfigKeyWarning`. Con `Evaluator(strict_config=True)` pasa a ser un error.

## Selección de métricas

Cada entrada de `metrics` es o bien el id de una métrica (`fidelity.ks`) o bien una abreviatura que se expande a todas las métricas que cuelgan de un nodo de la taxonomía:

| Entrada | Se expande a |
|---|---|
| `fidelity` | Todas las métricas de fidelidad |
| `fidelity.marginal` | Las 18 métricas de `tails`, `scales` y `coverage` |
| `fidelity.marginal.tails` | Las 7 métricas de cola |
| `fidelity.ks` | Solo esa métrica |

Un id desconocido detiene la ejecución con un `ConfigError`.

!!! note "Por qué las configuraciones de ejemplo usan solo `utility.tstr` y `utility.log_loss`"
    Las configuraciones de `metis/configs/` miden la utilidad como sustituto de los datos reales de entrenamiento, que es lo que mide TSTR. TTS, TRTS y TTRS miden otras cosas. TTS y TRTS miden lo fácil que es aprender la tabla sintética por sí sola. TTRS mezcla filas de entrenamiento reales y sintéticas, así que una tabla sintética inútil sigue sacando una nota alta. `utility.log_loss` puntúa los mismos modelos TSTR por su log-loss: un modelo entrenado con etiquetas ruidosas puede ordenar bien las filas reales y aun así no estar seguro de ellas.

!!! warning "La abreviatura `privacy`"
    `privacy` también se expande a `privacy.differential_privacy`. Esa métrica necesita un ε declarado (`evaluation.metric_params`) o un generador que lo informe. Sin ninguno de los dos, su valor es NaN con un error. Por eso las configuraciones de ejemplo enumeran las tres subcategorías `privacy.dataset_based.*`.

## Parámetros por métrica

Los argumentos del constructor de cualquier métrica van en `evaluation.metric_params`. Se comprueban contra la firma de la métrica, y un argumento desconocido hace que esa métrica falle con un error claro:

```yaml
evaluation:
  metric_params:
    privacy.k_anonymity: {quasi_identifiers: [age, gender, height], target_k: 5}
    privacy.inference_attack: {sensitive_columns: [cardio]}
    privacy.differential_privacy: {epsilon: 1.0}
```

## Migrar una configuración de METIS 1.x

METIS 2.0 rechaza los tipos de columna antiguos y la clave `ranges` con un error explícito:

| 1.x | METIS 2.0 |
|---|---|
| `categorical`, `boolean`, `text`, `code_numeric` | `nominal` |
| `datetime` | `continuous` con `datetime: true` |
| `geospatial` | `continuous` |
| `discrete` con `ranges` | `discrete` con `levels` (lista cerrada) o `step` (rejilla) |
| categorías ordenadas | `ordinal` con `levels`, del primero al último |

`calibration.tune_aggregators` se sigue aceptando, pero se ignora con un `DeprecationWarning`. Los operadores de agregación son fijos en METIS 2.0. Los ficheros de calibración con el formato antiguo por familias se rechazan, así que vuelve a ejecutar la calibración.
