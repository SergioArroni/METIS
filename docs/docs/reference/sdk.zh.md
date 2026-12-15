# Python SDK

```python
from metis import Evaluator, evaluate_from_config
```

这两个名字都从 `metis.interface.sdk` 延迟加载，因此 `import metis` 依然很轻量。

## `evaluate_from_config`

```python
evaluate_from_config(config_path: str) -> RunSummary
```

根据 YAML 文件运行完整流水线。它与 `metis evaluate` 相同：加载文件，查找或执行校准，并写出报告。

## `Evaluator`

```python
Evaluator(
    *,
    cache_reference: bool = True,
    max_cached_references: int = 4,
    strict_config: bool = False,
)
```

| 参数 | 说明 |
|---|---|
| `cache_reference` | 当多次 `evaluate` 调用使用相同的真实表和 `data` 配置时，复用预处理后的真实表。预处理会去掉 `id` 列，并在真实行上拟合类型转换器。缓存键是内容哈希，因此原地修改表会使其失效。有无缓存结果完全相同。 |
| `max_cached_references` | 参照的 LRU 缓存大小 |
| `strict_config` | 遇到未知配置键时抛出 `ConfigError`，而不是发出警告 |

### `run_from_config`

```python
ev.run_from_config(config_path: str) -> RunSummary
```

与 `evaluate_from_config` 相同。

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

评估已加载的 DataFrame。不读取任何文件，也不写出报告。

| 参数 | 说明 |
|---|---|
| `real` | 生成器训练所用的真实行 |
| `synth` | 合成表 |
| `config` | 结构与 YAML 相同。需要 `data.schema`（或 `"auto"`）和非空的 `metrics`。`data` 下的路径不会被使用。 |
| `seed` | 为 `None` 时依次使用 `evaluation.seed`、`reproducibility.seed`，最后是 42 |
| `holdout` | 生成器从未见过的真实行。其预处理方式与 `real` 完全相同，然后交给各指标。 |
| `utility_signal` | 针对该真实表调用 `measure_utility_signal` 的结果 |

!!! warning "留出集"
    没有 `holdout` 时，只要运行了任一隐私指标，`evaluate` 就会发出 `MissingHoldoutWarning`，并把该消息加入 `summary.artifacts["warnings"]`。此时八个基于数据集的隐私指标为 `not_applicable`。

!!! warning "校准"
    `evaluate` 没有配置文件路径，因此不会运行校准，也不会查找校准缓存。要得到校准后的得分，请将 `config["calibration"]["bounds_file"]` 设为一个边界文件（例如由 `metis calibrate` 写出的文件）。不设置时，得分只经过协调。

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

该方法**一次性**判定 `real` 是否含有可供效用指标使用的信号。判定规则是 TTR 增益大于 3·√2·σ，其中 σ 由 `n_half_samples` 个半样本估计，而不是单次评估所用的五个。它还会确定效用尺度的锚点。把结果传给针对同一真实表的每一次 `evaluate`：这些调用就只训练合成数据相关的策略，并且都遵循同一个判定。当配置中没有目标列或无法测量任何内容时，返回 `None`。

```python
ev = Evaluator()
signal = ev.measure_utility_signal(real, config, holdout=holdout)
for synth in candidates:
    summary = ev.evaluate(real, synth, config, holdout=holdout, utility_signal=signal)
    print(summary.aggregates["composite_score"])
```

校准边界文件中已经包含这一判定。显式传入的 `utility_signal=` 优先于它。

### `clear_cache`

```python
ev.clear_cache() -> None
```

清除所有缓存的参照。

## `RunSummary`

| 属性 | 内容 |
|---|---|
| `plan` | `EvalPlan`：`metric_ids`（展开简写之后）、`seed`、`cv_splits` |
| `results` | `MetricResult` 列表（`id`、`value`、`details`、`family`、`purpose_tags`、`status`） |
| `aggregates` | 得分与诊断信息（见下文） |
| `artifacts` | `warnings`、`schema_applied`、`excluded_id_columns`、`seed`、行数统计（`rows`、`rows_compared`、`rows_before_equalising`、`synth_cells_invalid`、`synth_rows_with_invalid`）、`constraints`、`inferred_schema`（使用 `schema: auto` 时）、溯源信息 |

`aggregates` 的主要键：

| 键 | 内容 |
|---|---|
| `composite_score` | 总分（没有任何维度得分时为 NaN） |
| `fidelity_score`, `utility_score`, `privacy_score` | 各维度得分 |
| `<dimension>_score_raw` | 校准前的值 |
| `<dimension>_count` | 该维度中实际运行的指标数 |
| `<dimension>_not_applicable`, `<dimension>_failed_metrics`, `<dimension>_complete` | 未计入的部分 |
| `hierarchy` | 各类别和子类别的得分 |
| `calibration_method`, `calibrated_metrics`, `calibration_excluded`, `calibration_missing`, `calibration_errors`, `calibration_warnings`, `composite_score_calibrated` | 校准信息（使用边界时） |
| `composite_families`, `composite_weights` | 参与总分的维度及其权重 |
| `total_metrics`, `successful_metrics`, `not_applicable_metrics`, `failed_metrics` | 计数 |

## 底层入口

| 对象 | 模块 | 用途 |
|---|---|---|
| `Orchestrator` | `metis.application.orchestrator` | `run(path)`, `evaluate_dataframes(real, synth, config, seed, skip_reports=True, config_path=None, *, holdout, reference, utility_signal)`, `prepare_reference(real, config)` |
| `infer_schema`, `InferenceThresholds` | `metis.infrastructure.typing` | schema 推断 |
| `CalibrationBounds`, `MetricCalibrator` | `metis.calibrate` | 加载、查看或计算边界 |
| `BenchmarkOrchestrator`, `BenchmarkReporter`, `GeneratorRegistry` | `metis.sota_models` | 基准测试 |
| `register` | `metis.infrastructure.metrics.registry` | 注册指标 |
| `validate`, `register_function` | `metis.infrastructure.constraints` | 领域规则 |

向 `Orchestrator.evaluate_dataframes` 传入 `config_path=` 后，会根据该 YAML 查找校准结果，基准测试就是这样做的。
