# Architecture

METIS is a layered package. The domain defines contracts. The application chains pipeline steps that satisfy them. The infrastructure implements metrics, casting, rules and reports. The interface exposes the CLI and the SDK.

```text
metis/
├── domain/          contracts (Protocols), entities, errors, taxonomy
├── application/     orchestrator, pipeline steps, hierarchical aggregator
├── infrastructure/
│   ├── metrics/     fidelity/, utility/, privacy/, aggregation/ (ssd), registry
│   ├── preprocess/  SimpleCaster: schema → categorical and numeric views
│   ├── typing/      schema inference (metis infer-schema)
│   ├── constraints/ domain rules (transversal axis)
│   ├── reporting/   JSON and Markdown reporters
│   ├── io/          CSV and Parquet loaders
│   └── runtime/     config loading and validation, logging, caches
├── calibrate/       per-metric bounds: strategies, cache, utility signal
├── shared/          harmonization map, anchors, splits, aggregation functions
├── sota_models/     generators and the benchmark (comparison/)
└── interface/       cli.py, sdk.py
```

## Pipeline

`metis.application.orchestrator.Orchestrator` runs one evaluation as a chain of steps. Each step satisfies a Protocol of `metis/domain/contracts.py` and can be replaced (they are injected in the constructor).

```mermaid
flowchart LR
    A[Load] --> B[Preprocess]
    B --> C[Validate]
    C --> D[Domain rules]
    D --> E[Equal sizes]
    E --> F[Calibrate]
    F --> G[Evaluate]
    G --> H[Aggregate]
    H --> I[Report]
```

| Step | Class | Does |
|---|---|---|
| Load | `pipeline.loader.DataLoader` | Reads `data.real`, `data.synthetic`, `data.holdout` (CSV, or Parquet by extension) |
| Preprocess | `pipeline.preprocessor.DataPreprocessor` | Resolves `schema: auto`, strips `id` columns, fits the caster on the real table and applies it to the synthetic and holdout tables. Missing values are kept. Unreadable values become missing and are counted. |
| Validate | `pipeline.validator.DataValidator` | Integrity checks: hard failures raise, soft issues become warnings. The holdout must have the real columns. |
| Domain rules | `infrastructure.constraints.validate` | Checks every rule on the whole synthetic table (and the real one). The report goes to the artifacts. |
| Equal sizes | `orchestrator.equal_sizes` | Subsamples the larger of real and synthetic to the size of the smaller. Privacy keeps the whole tables. |
| Calibrate | `pipeline.calibrator.CalibrationStep` | Loads `bounds_file`, or finds or computes cached bounds |
| Evaluate | `pipeline.evaluator.MetricEvaluator` | Instantiates each metric with its `metric_params` and feeds it the right view (categorical, numeric or full) and the context (target, holdout, seed, utility signal) |
| Aggregate | `pipeline.aggregator.ResultAggregator` → `application.aggregator.Aggregator` | Calibration per metric, then L1–L4 |
| Report | `pipeline.reporter.ReportGenerator` | Every format in `report.formats` |

With `evaluation.n_runs > 1` the pipeline runs once per seed (`seed`, `seed + 1`, …). Each run is saved to `<output_dir>/__runs__/run_<i>.json`. The final summary averages each metric over the runs and recomputes the aggregates from those means. Cross-run statistics are added under `multi_run_statistics`.

## Registries

| Registry | Module | Holds |
|---|---|---|
| Metrics | `metis.infrastructure.metrics.registry` | `@register("<dimension>.<name>")` classes |
| Reporters | `metis.infrastructure.reporting.registry` | `json`, `md` (alias `markdown`) |
| Generators | `metis.sota_models.generators.registry.GeneratorRegistry` | Benchmark generators by key |
| Rule functions | `metis.infrastructure.constraints.FUNCTIONS` | Functions available to `derived` rules |
| Aggregation functions | `metis.shared.aggregation_registry` | `mean`, `median`, `ssd`, `fsd` and others used by the aggregator |

## Data views

The caster turns the schema into three views of each table:

- **`cat`**: `nominal` columns and the levels of `ordinal` columns, as normalized strings;
- **`num`**: `continuous` and `discrete` columns, the rank `<col>__ord` of each ordinal, and `<col>__ts` (seconds) for each datetime;
- **`full`**: both views together.

Every metric declares which view it needs. Ordinals are counted once per pair of variables in each metric. See [Types and schema](types-and-schema.md).

## Results

Each metric returns a `MetricResult` (`id`, `value`, `details`, `family`, `purpose_tags`, `status`). The `status` is one of:

- `ok`: a finite value;
- `not_applicable`: the metric does not apply to these data or this config, with `details["reason"]`;
- `error`: it should have worked and failed, with `details["error"]`.

A run returns a `RunSummary` with `plan`, `results`, `aggregates` and `artifacts`.
