# Arquitectura

METIS es un paquete por capas. El dominio define los contratos. La aplicación encadena los pasos del pipeline que los cumplen. La infraestructura implementa las métricas, la conversión de tipos, las reglas y los informes. La interfaz expone la CLI y el SDK.

```text
metis/
├── domain/          contratos (Protocols), entidades, errores, taxonomía
├── application/     orquestador, pasos del pipeline, agregador jerárquico
├── infrastructure/
│   ├── metrics/     fidelity/, utility/, privacy/, aggregation/ (ssd), registry
│   ├── preprocess/  SimpleCaster: esquema → vistas categórica y numérica
│   ├── typing/      inferencia del esquema (metis infer-schema)
│   ├── constraints/ reglas de dominio (eje transversal)
│   ├── reporting/   emisores de informes JSON y Markdown
│   ├── io/          cargadores de CSV y Parquet
│   └── runtime/     carga y validación de la configuración, logging, cachés
├── calibrate/       cotas por métrica: estrategias, caché, señal de utilidad
├── shared/          mapa de armonización, anclas, particiones, funciones de agregación
├── sota_models/     generadores y el benchmark (comparison/)
└── interface/       cli.py, sdk.py
```

## Pipeline

`metis.application.orchestrator.Orchestrator` ejecuta una evaluación como una cadena de pasos. Cada paso cumple un Protocol de `metis/domain/contracts.py` y se puede sustituir (los pasos se inyectan en el constructor).

```mermaid
flowchart LR
    A[Carga] --> B[Preprocesado]
    B --> C[Validación]
    C --> D[Reglas de dominio]
    D --> E[Tamaños iguales]
    E --> F[Calibración]
    F --> G[Evaluación]
    G --> H[Agregación]
    H --> I[Informe]
```

| Paso | Clase | Qué hace |
|---|---|---|
| Carga | `pipeline.loader.DataLoader` | Lee `data.real`, `data.synthetic`, `data.holdout` (CSV, o Parquet según la extensión) |
| Preprocesado | `pipeline.preprocessor.DataPreprocessor` | Resuelve `schema: auto`, quita las columnas `id`, ajusta el conversor sobre la tabla real y lo aplica a las tablas sintética y de *holdout*. Los valores ausentes se conservan. Los valores ilegibles pasan a ser ausentes y se cuentan. |
| Validación | `pipeline.validator.DataValidator` | Comprobaciones de integridad: los fallos graves lanzan un error y los leves se convierten en avisos. El holdout debe tener las columnas de la tabla real. |
| Reglas de dominio | `infrastructure.constraints.validate` | Comprueba cada regla sobre toda la tabla sintética (y sobre la real). El informe va a los artefactos. |
| Tamaños iguales | `orchestrator.equal_sizes` | Submuestrea la mayor de las dos tablas, real y sintética, al tamaño de la menor. La privacidad conserva las tablas completas. |
| Calibración | `pipeline.calibrator.CalibrationStep` | Carga `bounds_file`, o busca las cotas en la caché o las calcula |
| Evaluación | `pipeline.evaluator.MetricEvaluator` | Instancia cada métrica con sus `metric_params` y le pasa la vista adecuada (categórica, numérica o completa) y el contexto (variable objetivo, holdout, semilla, señal de utilidad) |
| Agregación | `pipeline.aggregator.ResultAggregator` → `application.aggregator.Aggregator` | Calibración por métrica y después L1–L4 |
| Informe | `pipeline.reporter.ReportGenerator` | Cada formato de `report.formats` |

Con `evaluation.n_runs > 1` el pipeline se ejecuta una vez por semilla (`seed`, `seed + 1`, …). Cada ejecución se guarda en `<output_dir>/__runs__/run_<i>.json`. El resumen final promedia cada métrica sobre las ejecuciones y recalcula los agregados a partir de esas medias. Las estadísticas entre ejecuciones se añaden bajo `multi_run_statistics`.

## Registros

| Registro | Módulo | Contiene |
|---|---|---|
| Métricas | `metis.infrastructure.metrics.registry` | Clases con `@register("<dimension>.<name>")` |
| Emisores de informes | `metis.infrastructure.reporting.registry` | `json`, `md` (alias `markdown`) |
| Generadores | `metis.sota_models.generators.registry.GeneratorRegistry` | Generadores del benchmark por clave |
| Funciones de reglas | `metis.infrastructure.constraints.FUNCTIONS` | Funciones disponibles para las reglas `derived` |
| Funciones de agregación | `metis.shared.aggregation_registry` | `mean`, `median`, `ssd`, `fsd` y otras que usa el agregador |

## Vistas de los datos

El conversor transforma el esquema en tres vistas de cada tabla:

- **`cat`**: las columnas `nominal` y los niveles de las columnas `ordinal`, como cadenas normalizadas;
- **`num`**: las columnas `continuous` y `discrete`, la posición `<col>__ord` de cada ordinal y `<col>__ts` (en segundos) de cada fecha;
- **`full`**: las dos vistas juntas.

Cada métrica declara qué vista necesita. En cada métrica, los ordinales se cuentan una vez por par de variables. Consulta [Tipos y esquema](types-and-schema.md).

## Resultados

Cada métrica devuelve un `MetricResult` (`id`, `value`, `details`, `family`, `purpose_tags`, `status`). El `status` es uno de estos:

- `ok`: un valor finito;
- `not_applicable`: la métrica no se aplica a estos datos o a esta configuración, con `details["reason"]`;
- `error`: debería haber funcionado y ha fallado, con `details["error"]`.

Una ejecución devuelve un `RunSummary` con `plan`, `results`, `aggregates` y `artifacts`.
