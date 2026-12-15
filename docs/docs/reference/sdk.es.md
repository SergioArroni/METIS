# SDK de Python

```python
from metis import Evaluator, evaluate_from_config
```

Los dos nombres se cargan de forma diferida desde `metis.interface.sdk`, así que `import metis` sigue siendo ligero.

## `evaluate_from_config`

```python
evaluate_from_config(config_path: str) -> RunSummary
```

Ejecuta el proceso completo a partir de un fichero YAML. Equivale a `metis evaluate`: carga los ficheros, encuentra o ejecuta la calibración y escribe los informes.

## `Evaluator`

```python
Evaluator(
    *,
    cache_reference: bool = True,
    max_cached_references: int = 4,
    strict_config: bool = False,
)
```

| Argumento | Descripción |
|---|---|
| `cache_reference` | Reutiliza la tabla real preprocesada entre llamadas a `evaluate` con la misma tabla real y la misma configuración `data`. El preprocesado quita las columnas `id` y ajusta el conversor de tipos sobre las filas reales. La clave es un hash del contenido, así que modificar la tabla en su sitio la invalida. Los resultados son idénticos con caché y sin ella. |
| `max_cached_references` | Tamaño de la caché LRU de referencias |
| `strict_config` | Lanza un `ConfigError` ante claves de configuración desconocidas en lugar de dar un aviso |

### `run_from_config`

```python
ev.run_from_config(config_path: str) -> RunSummary
```

Igual que `evaluate_from_config`.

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

Evalúa DataFrames ya cargados. No lee ficheros ni escribe informes.

| Argumento | Descripción |
|---|---|
| `real` | Las filas reales con las que se entrenó el generador |
| `synth` | La tabla sintética |
| `config` | La misma estructura que el YAML. Necesita `data.schema` (o `"auto"`) y un `metrics` no vacío. Las rutas bajo `data` no se usan. |
| `seed` | `None` usa `evaluation.seed`, después `reproducibility.seed` y, si no, 42 |
| `holdout` | Filas reales que el generador nunca vio. Se preprocesan exactamente igual que `real` y se pasan a las métricas. |
| `utility_signal` | El resultado de `measure_utility_signal` para esta tabla real |

!!! warning "Holdout"
    Sin `holdout`, si se ejecutó alguna métrica de privacidad, `evaluate` emite un `MissingHoldoutWarning` y añade el mensaje a `summary.artifacts["warnings"]`. Las ocho métricas de privacidad basadas en el conjunto de datos son entonces `not_applicable`.

!!! warning "Calibración"
    `evaluate` no tiene ruta de configuración, así que no ejecuta la calibración ni busca su caché. Pon en `config["calibration"]["bounds_file"]` un fichero de cotas (por ejemplo, uno escrito por `metis calibrate`) para obtener notas calibradas. Sin él, las notas solo están armonizadas.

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

Decide **una sola vez** si `real` tiene señal para las métricas de utilidad. La regla es una ganancia de TTR por encima de 3·√2·σ, con σ estimada a partir de `n_half_samples` semimuestras en lugar de las cinco de una evaluación suelta. También fija las anclas de la escala de utilidad. Pasa el resultado a cada `evaluate` de la misma tabla real: así solo entrenan las estrategias sintéticas y todas siguen la misma decisión. Devuelve `None` cuando la configuración no tiene objetivo o no se ha podido medir nada.

```python
ev = Evaluator()
signal = ev.measure_utility_signal(real, config, holdout=holdout)
for synth in candidates:
    summary = ev.evaluate(real, synth, config, holdout=holdout, utility_signal=signal)
    print(summary.aggregates["composite_score"])
```

Un fichero de cotas de calibración ya incluye esta decisión. Un `utility_signal=` explícito tiene prioridad sobre él.

### `clear_cache`

```python
ev.clear_cache() -> None
```

Olvida todas las referencias guardadas en caché.

## `RunSummary`

| Atributo | Contenido |
|---|---|
| `plan` | `EvalPlan`: `metric_ids` (tras expandir las abreviaturas), `seed`, `cv_splits` |
| `results` | Lista de `MetricResult` (`id`, `value`, `details`, `family`, `purpose_tags`, `status`) |
| `aggregates` | Notas y diagnósticos (ver más abajo) |
| `artifacts` | `warnings`, `schema_applied`, `excluded_id_columns`, `seed`, recuentos de filas (`rows`, `rows_compared`, `rows_before_equalising`, `synth_cells_invalid`, `synth_rows_with_invalid`), `constraints`, `inferred_schema` (con `schema: auto`), procedencia |

Claves principales de `aggregates`:

| Clave | Contenido |
|---|---|
| `composite_score` | Nota compuesta (NaN si ninguna dimensión tiene nota) |
| `fidelity_score`, `utility_score`, `privacy_score` | Notas de las dimensiones |
| `<dimension>_score_raw` | Antes de la calibración |
| `<dimension>_count` | Métricas de la dimensión que se ejecutaron |
| `<dimension>_not_applicable`, `<dimension>_failed_metrics`, `<dimension>_complete` | Lo que no entró |
| `hierarchy` | Notas de las categorías y subcategorías |
| `calibration_method`, `calibrated_metrics`, `calibration_excluded`, `calibration_missing`, `calibration_errors`, `calibration_warnings`, `composite_score_calibrated` | Calibración (cuando se usan cotas) |
| `composite_families`, `composite_weights` | Dimensiones de la nota compuesta y sus pesos |
| `total_metrics`, `successful_metrics`, `not_applicable_metrics`, `failed_metrics` | Recuentos |

## Puntos de entrada de bajo nivel

| Objeto | Módulo | Uso |
|---|---|---|
| `Orchestrator` | `metis.application.orchestrator` | `run(path)`, `evaluate_dataframes(real, synth, config, seed, skip_reports=True, config_path=None, *, holdout, reference, utility_signal)`, `prepare_reference(real, config)` |
| `infer_schema`, `InferenceThresholds` | `metis.infrastructure.typing` | Inferencia del esquema |
| `CalibrationBounds`, `MetricCalibrator` | `metis.calibrate` | Cargar, inspeccionar o calcular cotas |
| `BenchmarkOrchestrator`, `BenchmarkReporter`, `GeneratorRegistry` | `metis.sota_models` | Benchmark |
| `register` | `metis.infrastructure.metrics.registry` | Registrar una métrica |
| `validate`, `register_function` | `metis.infrastructure.constraints` | Reglas de dominio |

Pasar `config_path=` a `Orchestrator.evaluate_dataframes` activa la búsqueda de la calibración a partir de ese YAML, como hace el benchmark.
