# 配置参考（YAML）

按节列出 METIS 读取的所有键。已知键的列表是 `metis/infrastructure/runtime/config.py` 中的 `KNOWN_CONFIG_KEYS`。这些节中出现其他任何键都会产生 `UnknownConfigKeyWarning`，使用 `Evaluator(strict_config=True)` 时则会报错。`metrics` 和 `benchmark` 在顶层之下的内容不受限制。

凡是路径或分隔符可选的地方，字符串 `"None"` 都被视为无值。

## `data`（必需）

| 键 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `real` | path | **必需** | 真实表：生成器训练所用的行。CSV，或根据扩展名（`.parquet`、`.pq`）读取 Parquet。 |
| `synthetic` | path | **键必需** | 合成表。对于 `metis calibrate` 和基准测试可以是 `"None"`。`metis evaluate` 需要真实路径。 |
| `holdout` | path | 无 | 生成器从未见过的真实行。**基于数据集的隐私指标必需。** |
| `target` | str | 无 | 目标列。效用指标必需，也是若干隐私指标的默认敏感列。 |
| `task_type` | str | 自动推断 | `classification` 或 `regression` |
| `schema` | mapping 或 `auto` | **必需** | `{column: type}`。见[类型与模式](../concepts/types-and-schema.md)。`auto` 在运行时推断类型。 |
| `constraints` | mapping | 无 | 领域规则。见 [`data.constraints`](#dataconstraints)。 |
| `separator` | str | `,` | 所有表的 CSV 分隔符 |
| `real_separator` | str | `separator` | `real` 的分隔符 |
| `synth_separator` | str | `separator` | `synthetic` 的分隔符 |
| `holdout_separator` | str | `real_separator`，其次 `separator` | `holdout` 的分隔符 |
| `dtypes` | mapping | `{}` | 会被接受并保存在数据集规格中。内置步骤不使用它。 |

### 列类型

```yaml
schema:
  col_a: nominal
  col_b: {type: ordinal, levels: [low, mid, high]}      # levels 必需
  col_c: continuous
  col_d: {type: continuous, datetime: true}             # 秒
  col_e: {type: discrete, levels: [0, 1, 2, 3]}         # 封闭集合
  col_f: {type: discrete, step: 0.5}                    # 格点
  col_g: discrete                                       # 取值较少时，定义域 = 真实值
  col_h: id                                             # 排除
```

`categorical`、`boolean`、`text`、`code_numeric`、`datetime`、`geospatial` 以及键 `ranges` 会报错，并指出各自的替代写法。

### `data.constraints` { #dataconstraints }

| 键 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `missing` | str | `not_applicable` | `not_applicable`、`violates` 或 `any_category` |
| `tolerance` | [0, 1) 内的 float | `0.0` | 仍报告为 `ok` 的最大违规比例 |
| `from_schema` | bool | `true` | 根据 schema 中的 `levels` 和 `step` 推导规则 |
| `rules` | list | `[]` | 单键映射：`range`、`allowed`、`grid`、`compare`、`linear`、`derived`、`present`、`absent`、`conditional` |
| `domains` | mapping | `{}` | 对每个条件列，给出缺失的条件值可能代表的取值（`any_category`） |

各规则的字段见[领域规则](../concepts/domain-rules.md)。

## `metrics`（必需）

由指标 id（`fidelity.ks`）或分类体系简写（`fidelity`、`fidelity.marginal`、`fidelity.marginal.tails`）组成的非空列表。未知 id 会抛出 `ConfigError`。见[指标](metrics.md)。

## `reproducibility`

| 键 | 默认值 | 说明 |
|---|---|---|
| `seed` | 42 | 评估、校准和基准测试的基础种子 |

## `evaluation`

| 键 | 默认值 | 说明 |
|---|---|---|
| `n_runs` | 1 | 运行次数，种子依次为 `seed`、`seed+1`、…。汇总结果对各次运行的指标取平均。 |
| `seed` | `reproducibility.seed` | 覆盖评估种子 |
| `metric_params` | `{}` | `{metric_id: {argument: value}}`，会对照各指标的构造函数检查 |
| `ml_efficiency_config` | `{}` | 效用选项：`strategies`、`n_splits`、`n_runs`、`thread_count`、`cache_ttr`（见[指标](metrics.md#utility)） |
| `cv_splits` | 3 | 记录在计划和报告中。内置指标不使用它。 |

## `calibration`

当该节存在且非空时启用校准。见[校准](../concepts/calibration.md)。

| 键 | 默认值 | 说明 |
|---|---|---|
| `n_iterations` | 10 | 每个参照的迭代次数 |
| `sample_percentage` | 100.0 | 用于限定各部分大小的真实表比例 |
| `base_seed` | `reproducibility.seed` | 校准种子为 `base_seed + 1000 + i` |
| `n_jobs` | 1 | 为兼容性而保留。迭代按顺序执行。 |
| `force` | `false` | 忽略缓存，重新校准 |
| `cache_dir` | `metis/calibrate/cache` | 边界的缓存目录 |
| `bounds_file` | 无 | 加载该边界文件并跳过缓存 |
| `enabled` | 开启 | `false` 关闭校准 |
| `mode` | 无 | `default` 关闭校准 |

!!! warning "`calibration.split`"
    校准还会读取 `calibration.split`，即训练 / 留出 / 未见三部分的比例。该键不在已知键列表中，因此会产生警告。建议使用 `benchmark.split`，它会为两者设置相同的比例。

## `aggregation`

| 键 | 默认值 | 说明 |
|---|---|---|
| `risk_aversion` | 3 | L3 和 L4 层 `ssd` 算子的 λ。必须为正数。 |
| `weights` | 全部为 1 | `{node: weight}`，可作用于分类体系的任意节点，权重相对于同级节点。0 表示排除该节点。 |

权重的键可以是维度（`utility`）、类别（`fidelity.marginal`）、子类别（`fidelity.marginal.tails`）或指标（`fidelity.ks` 或 `fidelity.marginal.tails.ks`）。见[聚合](../concepts/aggregation.md#weights)。

## `report`

没有这一节时不写任何报告。当 `evaluation.n_runs > 1` 时，每次运行的文件仍会写到 `reports/evaluation_run/__runs__/`。如果有这一节，则 `formats` 和 `output_dir` 为必需。

| 键 | 默认值 | 说明 |
|---|---|---|
| `formats` | **必需** | `json`、`md`、`markdown` 或已注册的自定义格式中的任意几种 |
| `output_dir` | **必需** | `summary.json`、`all_metrics.json`、`summary.md` 的输出目录 |
| `include_details` | `true` | 在 `summary.md` 中包含各指标的详情 |
| `include_artifacts` | `false` | 在 `all_metrics.json` 中包含运行产物 |

## `benchmark`

仅由 `BenchmarkOrchestrator` 读取。见[基准测试](../guides/benchmark.md)。

| 键 | 默认值 | 说明 |
|---|---|---|
| `generators` | **必需** | `{name: <registry key>, params: {...}}` 的列表 |
| `output_dir` | **必需** | `benchmark_results.json` 和合成表的输出目录 |
| `enabled` | `true` | 设为 `false` 时 `run_benchmark` 会抛出异常 |
| `n_runs` | 3 | 种子数量 |
| `sample_ratio` | 1.0 | 每条未见真实行对应的合成行数 |
| `persist_artifacts` | `true` | 将合成 CSV 保存在 `output_dir/synthetic_artifacts/` 下 |
| `split` | `[0.6, 0.2, 0.2]` | 训练 / 留出 / 未见三部分的比例，校准也使用它 |
| `statistical_test` | 无 | `{method, alpha}`。与设置一起保存。需将其传给 `BenchmarkReporter.generate_reports`。 |
