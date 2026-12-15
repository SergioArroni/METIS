# Referencia de configuración (YAML)

Todas las claves que lee METIS 2.0, por sección. La lista de claves conocidas es `KNOWN_CONFIG_KEYS` en `metis/infrastructure/runtime/config.py`. Cualquier otra clave en estas secciones produce un `UnknownConfigKeyWarning`, o un error con `Evaluator(strict_config=True)`. `metrics` y `benchmark` tienen forma libre por debajo de su nivel superior.

La cadena `"None"` se lee como ausencia de valor allí donde una ruta o un separador son opcionales.

## `data` (obligatoria)

| Clave | Tipo | Por defecto | Descripción |
|---|---|---|---|
| `real` | ruta | **obligatoria** | Tabla real: las filas con las que se entrenó el generador. CSV, o Parquet según la extensión (`.parquet`, `.pq`). |
| `synthetic` | ruta | **clave obligatoria** | Tabla sintética. Puede ser `"None"` para `metis calibrate` y el benchmark. `metis evaluate` necesita una ruta real. |
| `holdout` | ruta | ninguno | Filas reales que el generador nunca vio. **Obligatoria para las métricas de privacidad basadas en el conjunto de datos.** |
| `target` | str | ninguno | Columna objetivo. Obligatoria para la utilidad, y columna sensible por defecto de varias métricas de privacidad. |
| `task_type` | str | inferido | `classification` o `regression` |
| `schema` | mapeo o `auto` | **obligatoria** | `{column: type}`. Consulta [Tipos y esquema](../concepts/types-and-schema.md). `auto` infiere los tipos en tiempo de ejecución. |
| `constraints` | mapeo | ninguno | Reglas de dominio. Consulta [`data.constraints`](#dataconstraints). |
| `separator` | str | `,` | Separador CSV de todas las tablas |
| `real_separator` | str | `separator` | Separador de `real` |
| `synth_separator` | str | `separator` | Separador de `synthetic` |
| `holdout_separator` | str | `real_separator`, y si no, `separator` | Separador de `holdout` |
| `dtypes` | mapeo | `{}` | Se acepta y se guarda en la especificación del conjunto de datos. Los pasos incluidos no lo usan. |

### Tipos de columna

```yaml
schema:
  col_a: nominal
  col_b: {type: ordinal, levels: [low, mid, high]}      # levels obligatorio
  col_c: continuous
  col_d: {type: continuous, datetime: true}             # segundos
  col_e: {type: discrete, levels: [0, 1, 2, 3]}         # conjunto cerrado
  col_f: {type: discrete, step: 0.5}                    # rejilla
  col_g: discrete                                       # dominio = valores reales cuando son pocos
  col_h: id                                             # excluida
```

`categorical`, `boolean`, `text`, `code_numeric`, `datetime`, `geospatial` y la clave `ranges` lanzan un error que nombra su sustituto.

### `data.constraints` { #dataconstraints }

| Clave | Tipo | Por defecto | Descripción |
|---|---|---|---|
| `missing` | str | `not_applicable` | `not_applicable`, `violates` o `any_category` |
| `tolerance` | float en [0, 1) | `0.0` | Mayor proporción de incumplimientos que se informa como `ok` |
| `from_schema` | bool | `true` | Deriva reglas de `levels` y `step` del esquema |
| `rules` | lista | `[]` | Mapeos de una sola clave: `range`, `allowed`, `grid`, `compare`, `linear`, `derived`, `present`, `absent`, `conditional` |
| `domains` | mapeo | `{}` | Para cada columna de condición, los valores que puede representar una condición ausente (`any_category`) |

Consulta [Reglas de dominio](../concepts/domain-rules.md) para los campos de cada regla.

## `metrics` (obligatoria)

Una lista no vacía de ids de métricas (`fidelity.ks`) o de abreviaturas de la taxonomía (`fidelity`, `fidelity.marginal`, `fidelity.marginal.tails`). Los ids desconocidos lanzan un `ConfigError`. `evaluation.metric_ids` es la ubicación de 1.x y se sigue leyendo cuando falta `metrics`. Consulta [Métricas](metrics.md).

## `reproducibility`

| Clave | Por defecto | Descripción |
|---|---|---|
| `seed` | 42 | Semilla base de la evaluación, la calibración y el benchmark |

## `evaluation`

| Clave | Por defecto | Descripción |
|---|---|---|
| `n_runs` | 1 | Número de ejecuciones con semillas `seed`, `seed+1`, … El resumen promedia las métricas sobre las ejecuciones. |
| `seed` | `reproducibility.seed` | Sustituye la semilla de la evaluación |
| `metric_params` | `{}` | `{metric_id: {argument: value}}`, comprobado contra cada constructor |
| `ml_efficiency_config` | `{}` | Opciones de utilidad: `strategies`, `n_splits`, `n_runs`, `thread_count`, `cache_ttr` (consulta [Métricas](metrics.md#utility)) |
| `cv_splits` | 3 | Se registra en el plan y en los informes. Las métricas incluidas no lo usan. |
| `metric_ids` | ninguno | Ubicación antigua de la lista de métricas |

## `calibration`

La calibración está activa cuando esta sección existe y no está vacía. Consulta [Calibración](../concepts/calibration.md).

| Clave | Por defecto | Descripción |
|---|---|---|
| `n_iterations` | 10 | Iteraciones por referencia |
| `sample_percentage` | 100.0 | Proporción de la tabla real que acota el tamaño de las partes |
| `base_seed` | `reproducibility.seed` | Las semillas de calibración son `base_seed + 1000 + i` |
| `n_jobs` | 1 | Se acepta por compatibilidad. Las iteraciones se ejecutan en secuencia. |
| `force` | `false` | Ignora la caché y vuelve a calibrar |
| `cache_dir` | `metis/calibrate/cache` | Dónde se guardan en caché las cotas |
| `bounds_file` | ninguno | Carga este fichero de cotas y se salta la caché |
| `enabled` | activa | `false` desactiva la calibración |
| `mode` | ninguno | `default` desactiva la calibración |
| `aggregators_file` | ninguno | Heredada: un fichero de agregadores ajustados de METIS 1.x, que sustituye a los operadores fijos |
| `tune_aggregators` | `false` | Heredada: se acepta y se ignora, con un `DeprecationWarning` cuando vale `true` |

!!! warning "`calibration.split`"
    La calibración también lee `calibration.split`, tres fracciones entrenamiento / holdout / no vistas. Esa clave no está en la lista de claves conocidas, así que da un aviso. Es preferible `benchmark.split`, que fija las mismas fracciones para ambos.

## `aggregation`

| Clave | Por defecto | Descripción |
|---|---|---|
| `risk_aversion` | 3 | λ del operador `ssd` en L3 y L4. Tiene que ser un número positivo. |
| `weights` | todos 1 | `{node: weight}` sobre cualquier nodo de la taxonomía, relativo a sus hermanos. 0 excluye el nodo. |

Las claves de peso son una dimensión (`utility`), una categoría (`fidelity.marginal`), una subcategoría (`fidelity.marginal.tails`) o una métrica (`fidelity.ks` o `fidelity.marginal.tails.ks`). Consulta [Agregación](../concepts/aggregation.md#weights).

## `report`

Sin esta sección no se escribe ningún informe. Con `evaluation.n_runs > 1`, los ficheros de cada ejecución van igualmente a `reports/evaluation_run/__runs__/`. Si la sección está presente, `formats` y `output_dir` son obligatorias.

| Clave | Por defecto | Descripción |
|---|---|---|
| `formats` | **obligatoria** | Cualquiera de `json`, `md`, `markdown`, o un formato personalizado registrado |
| `output_dir` | **obligatoria** | Directorio de `summary.json`, `all_metrics.json` y `summary.md` |
| `include_details` | `true` | Detalles por métrica en `summary.md` |
| `include_artifacts` | `false` | Artefactos de la ejecución en `all_metrics.json` |

## `benchmark`

Solo la lee `BenchmarkOrchestrator`. Consulta [Benchmark](../guides/benchmark.md).

| Clave | Por defecto | Descripción |
|---|---|---|
| `generators` | **obligatoria** | Lista de `{name: <registry key>, params: {...}}` |
| `output_dir` | **obligatoria** | Directorio de `benchmark_results.json` y de las tablas sintéticas |
| `enabled` | `true` | `false` hace que `run_benchmark` lance un error |
| `n_runs` | 3 | Número de semillas |
| `sample_ratio` | 1.0 | Filas sintéticas por cada fila real no vista |
| `persist_artifacts` | `true` | Conserva los CSV sintéticos en `output_dir/synthetic_artifacts/` |
| `split` | `[0.6, 0.2, 0.2]` | Fracciones entrenamiento / holdout / no vistas, que usa también la calibración |
| `statistical_test` | ninguno | `{method, alpha}`. Se guarda con los ajustes. Pásalos a `BenchmarkReporter.generate_reports`. |
