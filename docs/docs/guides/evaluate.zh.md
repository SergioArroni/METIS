# 评估合成表

## 从命令行

```bash
metis evaluate --config config.yaml
```

配置需要 `data.real`、`data.synthetic`、`schema` 和 `metrics`。评估隐私需要加上 `data.holdout`，要得到校准后的分数需要 `calibration` 部分，要写出文件需要 `report` 部分。见[配置](../getting-started/configuration.md)。

命令会打印总分，并为 `calibration_warnings` 中的每一项打印一行。任何步骤失败时，它以 1 退出并输出一条 `Error:` 消息。

## 从 Python

```python
from metis import Evaluator, evaluate_from_config

summary = evaluate_from_config("config.yaml")            # 与 CLI 相同

ev = Evaluator()
summary = ev.evaluate(real_df, synth_df, config, holdout=holdout_df)
```

DataFrame API 的说明见 [Python SDK](../reference/sdk.md)。它不读取文件，也不写报告，并且会在多次调用之间缓存预处理后的真实表。

## 运行之前

- [x] **训练集 / 留出集划分。** `data.real` 中的真实表应当是生成器训练时用到的行，`data.holdout` 则是生成器从未见过的真实行。没有留出集时，基于数据集的隐私指标为 `not_applicable`。
- [x] **已检查模式。** 先用 `metis infer-schema` 生成草稿，再声明 ordinal 列及其 `levels`。
- [x] **目标列。** 效用需要 `data.target`（以及 `task_type`）。没有目标列时，效用指标为 `not_applicable`。
- [x] **校准。** 没有 `calibration` 部分时，分数经过协调但未经校准。
- [x] **表的大小。** 真实表和合成表按较小一方的大小比较（较大的一方会被下采样）。如果两者都远大于校准时使用的部分，校准后的分数会偏乐观，运行时会发出警告。

## 解读结果

### 分数

| 键 | 含义 |
|---|---|
| `composite_score` | 三个维度用 `ssd`（λ = 3）合并后的结果 |
| `fidelity_score`、`utility_score`、`privacy_score` | 各维度的分数，由其各类别用 `ssd` 合并 |
| `hierarchy` | 每个类别和子类别的分数 |
| `<dimension>_score_raw` | 校准前的同一分数 |

分数是相对于锚点而言的。1 表示与一份未见过的真实样本无法区分（保真度和隐私），或与真实训练数据同样有用（效用）。0 表示和噪声一样差、和副本一样泄露信息，或和不使用特征的模型一样无用。

### 分数之外要检查的内容

| 键 | 关注点 |
|---|---|
| `calibration_warnings` | 远低于另一份真实样本的指标，即使分数很高 |
| `<dimension>_not_applicable` | 不适用的指标，例如没有留出集或没有目标列 |
| `<dimension>_failed_metrics`、`<dimension>_complete` | 失败的指标：该维度的分数由更少的指标构成 |
| `calibration_excluded` | 在这张表上锚点落在自身噪声范围内的指标 |
| `constraints` | 被违反的领域规则，包括违规行的比例和 95 % 区间 |
| `artifacts["warnings"]` | 无法读取的合成值、未知的配置键、校准大小 |

## 报告文件

`report.formats` 可取 `json`、`md`（或 `markdown`）。文件写入 `report.output_dir`：

| 文件 | 格式 | 内容 |
|---|---|---|
| `summary.json` | `json` | `scores`（除层级结构外的所有聚合结果）、`metrics`（id、值、类别、子类别）、`hierarchy_breakdown`、`constraints`、`data_schema` |
| `all_metrics.json` | `json` | 评估计划、每个结果及其完整的 `details`，以及实际使用的模式。设置 `include_artifacts: true` 时还包含运行产物。 |
| `summary.md` | `md` | 可读的报告。除非设置 `include_details: false`，否则包含每个指标的详情。 |
| `__runs__/run_<i>.json` | （多次运行） | `evaluation.n_runs > 1` 时，每次运行一份精简摘要 |

```yaml
report:
  formats: ["json", "md"]
  output_dir: "reports/run_cardio"
  include_details: true      # 默认
  include_artifacts: false   # 默认
```

!!! note "报告与隐私"
    报告中的描述性统计会屏蔽小单元格。少于 5 行的类别会合并为 `__redacted__`，最多原样保留 50 个类别，其余合并为 `__other__`。可以用环境变量 `METIS_REDACT_MIN_COUNT` 和 `METIS_REDACT_TOP_K` 修改这些限制（设为 0 表示关闭）。

## 多次运行

```yaml
evaluation:
  n_runs: 5      # 当 reproducibility.seed: 42 时，种子为 42..46
```

每次运行在下采样和模型中使用各自的种子。摘要报告每个指标在多次运行上的均值，并用这些均值重新计算聚合结果。它还会加入 `multi_run_statistics` 和所用的种子。
