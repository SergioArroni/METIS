# Evaluar una tabla sintética

## Desde la línea de comandos

```bash
metis evaluate --config config.yaml
```

La configuración necesita `data.real`, `data.synthetic`, un `schema` y `metrics`. Añade `data.holdout` para la privacidad, una sección `calibration` para obtener notas calibradas y una sección `report` para escribir archivos. Consulta [Configuración](../getting-started/configuration.md).

La orden imprime la nota compuesta y una línea por cada entrada de `calibration_warnings`. Si algo falla, termina con código 1 y un mensaje `Error:`.

## Desde Python

```python
from metis import Evaluator, evaluate_from_config

summary = evaluate_from_config("config.yaml")            # igual que la CLI

ev = Evaluator()
summary = ev.evaluate(real_df, synth_df, config, holdout=holdout_df)
```

La API de DataFrame se describe en [SDK de Python](../reference/sdk.md). No lee archivos ni escribe informes, y guarda en caché la tabla real preprocesada entre llamadas.

## Antes de ejecutar

- [x] **Partición entrenamiento / *holdout*.** La tabla real de `data.real` deben ser las filas con las que se entrenó el generador, y `data.holdout`, filas reales que nunca vio. Sin holdout, las métricas de privacidad que trabajan sobre las tablas son `not_applicable`.
- [x] **Esquema revisado.** Haz un borrador con `metis infer-schema` y después declara los ordinales con sus `levels`.
- [x] **Variable objetivo.** `data.target` (y `task_type`) son obligatorios para la utilidad. Sin variable objetivo, las métricas de utilidad son `not_applicable`.
- [x] **Calibración.** Sin sección `calibration`, las notas están armonizadas pero no calibradas.
- [x] **Tamaño de las tablas.** La tabla real y la sintética se comparan al tamaño de la menor (la mayor se submuestrea). Si las dos son mucho mayores que las partes de la calibración, las notas calibradas son optimistas y la ejecución lo avisa.

## Cómo leer el resultado

### Notas

| Clave | Significado |
|---|---|
| `composite_score` | Las tres dimensiones combinadas con `ssd` (λ = 3) |
| `fidelity_score`, `utility_score`, `privacy_score` | Cada dimensión, a partir de sus categorías con `ssd` |
| `hierarchy` | La nota de cada categoría y subcategoría |
| `<dimension>_score_raw` | Lo mismo antes de la calibración |

Una nota es relativa a las anclas. 1 significa indistinguible de una muestra real no vista (fidelidad y privacidad) o tan útil como los datos reales de entrenamiento (utilidad). 0 significa tan malo como el ruido, con tantas fugas como una copia o tan inútil como un modelo sin predictores.

### Qué revisar además de las notas

| Clave | Qué buscar |
|---|---|
| `calibration_warnings` | Métricas muy por debajo de otra muestra real, aunque la nota sea alta |
| `<dimension>_not_applicable` | Métricas que no se aplicaron, por ejemplo por no haber holdout o variable objetivo |
| `<dimension>_failed_metrics`, `<dimension>_complete` | Métricas que fallaron: la nota de la dimensión se construye con menos métricas |
| `calibration_excluded` | Métricas cuyas anclas quedan dentro de su ruido en esta tabla |
| `constraints` | Reglas de dominio incumplidas, con la proporción de filas y un intervalo al 95 % |
| `artifacts["warnings"]` | Valores sintéticos ilegibles, claves de configuración desconocidas, el tamaño de la calibración |

## Archivos de informe

`report.formats` admite `json` y `md` (o `markdown`). Los archivos van a `report.output_dir`:

| Archivo | Formato | Contenido |
|---|---|---|
| `summary.json` | `json` | `scores` (todos los agregados salvo la jerarquía), `metrics` (id, valor, categoría, subcategoría), `hierarchy_breakdown`, `constraints`, `data_schema` |
| `all_metrics.json` | `json` | El plan, cada resultado con todos sus `details` y el esquema aplicado. Con `include_artifacts: true` contiene también los artefactos de la ejecución. |
| `summary.md` | `md` | Un informe legible. Incluye los detalles por métrica salvo con `include_details: false`. |
| `__runs__/run_<i>.json` | (varias ejecuciones) | Un resumen compacto por ejecución cuando `evaluation.n_runs > 1` |

```yaml
report:
  formats: ["json", "md"]
  output_dir: "reports/run_cardio"
  include_details: true      # por defecto
  include_artifacts: false   # por defecto
```

!!! note "Informes y privacidad"
    Las estadísticas descriptivas de los informes suprimen las celdas pequeñas. Las categorías con menos de 5 filas se agrupan como `__redacted__`, y como mucho se conservan tal cual 50 categorías; el resto se agrupa como `__other__`. Cambia estos límites con las variables de entorno `METIS_REDACT_MIN_COUNT` y `METIS_REDACT_TOP_K` (0 los desactiva).

## Varias ejecuciones

```yaml
evaluation:
  n_runs: 5      # semillas 42..46 con reproducibility.seed: 42
```

Cada ejecución usa su propia semilla para el submuestreo y para los modelos. El resumen da la media de cada métrica sobre las ejecuciones y recalcula los agregados a partir de esas medias. Añade `multi_run_statistics` y las semillas usadas.
