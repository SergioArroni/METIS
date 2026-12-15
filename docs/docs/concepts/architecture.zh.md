# 架构

METIS 是一个分层的包。领域层定义契约。应用层把满足这些契约的流水线步骤串起来。基础设施层实现指标、类型转换、规则和报告。接口层提供 CLI 和 SDK。

```text
metis/
├── domain/          契约（Protocols）、实体、错误、分类体系
├── application/     编排器、流水线步骤、层级聚合器
├── infrastructure/
│   ├── metrics/     fidelity/、utility/、privacy/、aggregation/（ssd）、注册表
│   ├── preprocess/  SimpleCaster：模式 → 类别视图和数值视图
│   ├── typing/      模式推断（metis infer-schema）
│   ├── constraints/ 领域规则（横向轴）
│   ├── reporting/   JSON 和 Markdown 报告器
│   ├── io/          CSV 和 Parquet 加载器
│   └── runtime/     配置加载与校验、日志、缓存
├── calibrate/       各指标的边界：策略、缓存、效用信号
├── shared/          协调映射表、锚点、数据划分、聚合函数
├── sota_models/     生成器和基准测试（comparison/）
└── interface/       cli.py、sdk.py
```

## 流水线

`metis.application.orchestrator.Orchestrator` 把一次评估作为一串步骤来运行。每个步骤都满足 `metis/domain/contracts.py` 中的一个 Protocol，并且可以替换（它们通过构造函数注入）。

```mermaid
flowchart LR
    A[加载] --> B[预处理]
    B --> C[校验]
    C --> D[领域规则]
    D --> E[等量化]
    E --> F[校准]
    F --> G[评估]
    G --> H[聚合]
    H --> I[报告]
```

| 步骤 | 类 | 作用 |
|---|---|---|
| 加载 | `pipeline.loader.DataLoader` | 读取 `data.real`、`data.synthetic`、`data.holdout`（CSV，或根据扩展名读取 Parquet） |
| 预处理 | `pipeline.preprocessor.DataPreprocessor` | 解析 `schema: auto`，去掉 `id` 列，在真实表上拟合类型转换器，并应用到合成表和留出集。缺失值保留。无法读取的值变为缺失值并计数。 |
| 校验 | `pipeline.validator.DataValidator` | 完整性检查：严重问题直接抛出异常，轻微问题变为警告。留出集必须包含真实表的列。 |
| 领域规则 | `infrastructure.constraints.validate` | 在整张合成表（以及真实表）上检查每条规则。报告写入运行产物。 |
| 等量化 | `orchestrator.equal_sizes` | 把真实表和合成表中较大的一方下采样到较小一方的大小。隐私指标使用完整的表。 |
| 校准 | `pipeline.calibrator.CalibrationStep` | 加载 `bounds_file`，或查找、计算缓存的边界 |
| 评估 | `pipeline.evaluator.MetricEvaluator` | 用各自的 `metric_params` 实例化每个指标，传入合适的视图（类别、数值或完整视图）和上下文（目标列、留出集、种子、效用信号） |
| 聚合 | `pipeline.aggregator.ResultAggregator` → `application.aggregator.Aggregator` | 先对每个指标做校准，再进行 L1–L4 聚合 |
| 报告 | `pipeline.reporter.ReportGenerator` | 输出 `report.formats` 中的每种格式 |

当 `evaluation.n_runs > 1` 时，流水线对每个种子（`seed`、`seed + 1`、…）运行一次。每次运行保存到 `<output_dir>/__runs__/run_<i>.json`。最终摘要对每个指标在多次运行上取平均，并用这些均值重新计算聚合结果。跨运行的统计量放在 `multi_run_statistics` 下。

## 注册表

| 注册表 | 模块 | 内容 |
|---|---|---|
| 指标 | `metis.infrastructure.metrics.registry` | 用 `@register("<dimension>.<name>")` 注册的类 |
| 报告器 | `metis.infrastructure.reporting.registry` | `json`、`md`（别名 `markdown`） |
| 生成器 | `metis.sota_models.generators.registry.GeneratorRegistry` | 按键注册的基准测试生成器 |
| 规则函数 | `metis.infrastructure.constraints.FUNCTIONS` | 可供 `derived` 规则使用的函数 |
| 聚合函数 | `metis.shared.aggregation_registry` | 聚合器使用的 `mean`、`median`、`ssd`、`fsd` 等 |

## 数据视图

类型转换器根据模式为每张表生成三种视图：

- **`cat`**：`nominal` 列和 `ordinal` 列的层级，以规范化字符串表示；
- **`num`**：`continuous` 和 `discrete` 列、每个 ordinal 列的秩 `<col>__ord`，以及每个日期时间列的 `<col>__ts`（秒）；
- **`full`**：两种视图合在一起。

每个指标都会声明自己需要哪种视图。在每个指标中，ordinal 列对每一对变量只计算一次。见[类型与模式](types-and-schema.md)。

## 结果

每个指标返回一个 `MetricResult`（`id`、`value`、`details`、`family`、`purpose_tags`、`status`）。`status` 取以下值之一：

- `ok`：有限值；
- `not_applicable`：该指标不适用于这些数据或这份配置，原因写在 `details["reason"]` 中；
- `error`：本应成功却失败了，错误写在 `details["error"]` 中。

一次运行返回一个 `RunSummary`，包含 `plan`、`results`、`aggregates` 和 `artifacts`。
