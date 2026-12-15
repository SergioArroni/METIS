# 扩展 METIS

METIS 以注册表为核心构建。添加指标、生成器、报告格式或规则函数都不需要改动流水线。

## 添加指标

### 1. 选择基类

| 度量对象 | 基类 | 模块 |
|---|---|---|
| 每次一个数值列 | `NumericColumnMetric` | `metis/infrastructure/metrics/fidelity/fidelity_base.py` |
| 每次一个类别列 | `CategoricalColumnMetric` | 同上 |
| 任意列 | `UniversalColumnMetric` | 同上 |
| 数值–数值列对 | `NumNumPairMetric` | 同上 |
| 数值–类别列对 | `NumCatPairMetric` | 同上 |
| 类别–类别列对 | `CatCatPairMetric` | 同上 |
| 基于表的隐私（需要留出集） | `AttackMetric`、`SyntacticMetric`、`EmpiricalSimilarityMetric`（均为 `DatasetPrivacyMetric`） | `metis/infrastructure/metrics/privacy/privacy_base.py` |
| 其他情况 | `MetricBase`（实现 `fit(real, synth, context)` 和 `compute() -> MetricResult`） | `metis/infrastructure/metrics/base.py` |

### 2. 编写并注册

按列计算的保真度指标只需要 `name`、`is_distance` 和 `_compute_column`，和 `fidelity.ks` 定义的三项相同：

```python
import pandas as pd
from scipy.stats import cramervonmises_2samp

from metis.infrastructure.metrics.registry import register
from metis.infrastructure.metrics.fidelity.fidelity_base import NumericColumnMetric


@register("fidelity.cvm")
class CramerVonMisesMetric(NumericColumnMetric):
    """每个数值列的 Cramér–von Mises 双样本统计量。"""

    name: str = "cvm"
    is_distance: bool = True        # 原始值越小 = 越接近真实数据

    def _compute_column(self, real_col: pd.Series, synth_col: pd.Series) -> float:
        return float(cramervonmises_2samp(real_col.values, synth_col.values).statistic)
```

模块一被导入，装饰器就把这个类加入全局注册表。对于包外的指标，要在运行评估前导入它所在的模块。对于内置指标，还要在 `_register_default_metrics`（`metis/infrastructure/metrics/registry.py`）中导入它。

### 3. 协调

在 `METRIC_NORMALIZATION_MAP`（`metis/shared/normalization.py`）中声明原始值如何映射到 [0, 1]。如果它是无界距离，在 `METRIC_NORMALIZATION_PARAMS` 中加一个尺度：

```python
from metis.shared.normalization import (
    METRIC_NORMALIZATION_MAP, METRIC_NORMALIZATION_PARAMS, NormalizationType,
)

METRIC_NORMALIZATION_MAP["fidelity.cvm"] = NormalizationType.UNBOUNDED_DISTANCE
METRIC_NORMALIZATION_PARAMS["fidelity.cvm"] = {"scale": 0.5}
```

!!! warning "警告"
    不在映射表中的指标会被当作**相似度**来协调（`clip(x, 0, 1)`），距离就会被反着解读。映射表也参与校准缓存键的计算，所以修改它会让已缓存的边界失效。

### 4. 放入分类体系

在 `metis/domain/taxonomy.py` 中把指标 id 加到某个子类别下。简写和权重的查找表在导入模块时构建，因此要修改源码，运行时修改这些字典不起作用。已注册但不在分类体系中的指标仍会运行，它会被聚合到所属维度下名为 `unknown` 的类别中。

### 5. 使用

```yaml
metrics:
  - "fidelity.cvm"
evaluation:
  metric_params:
    fidelity.cvm: {}          # 构造函数参数，会按函数签名检查
```

保真度和隐私指标会自动校准：校准会为 `metrics` 中的每个指标测量锚点。锚点落在自身噪声范围内的指标会被排除，并给出原因。

### 结果与状态

指标不适用时（例如没有对应类型的列），返回 `MetricResult.not_applicable(metric_id, family, reason)`。计算失败时，返回 NaN 值并在 `details["error"]` 中写明错误。聚合器会把这两种情况都排除在外并列出来，而不是当作 0 处理。

## 添加生成器 { #add-a-generator }

继承 `BaseGenerator`（`metis/sota_models/generators/base.py`）并注册：

```python
import numpy as np
import pandas as pd
from metis.sota_models import BaseGenerator, GeneratorRegistry


class ShuffleColumnsGenerator(BaseGenerator):
    """对每列独立抽样：保留边际分布，打破所有列间关系。"""

    def __init__(self, name: str = "Shuffle", random_state: int | None = None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.random_state = random_state

    def fit(self, real_data, categorical_columns=None, ordinal_columns=None,
            continuous_columns=None) -> None:
        self._real = real_data.reset_index(drop=True)

    def generate(self, n_samples: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        n = len(self._real)
        # 每列使用独立的行索引，因此列之间的关系都不会保留。
        return pd.DataFrame({
            c: self._real[c].to_numpy()[rng.integers(0, n, n_samples)]
            for c in self._real.columns
        })


GeneratorRegistry.register("shuffle", ShuffleColumnsGenerator)
```

基准测试会把 `random_state=<seed>` 以及 YAML 条目中的 `params` 传给构造函数。`fit` 接收训练部分，以及 `categorical_columns`、`ordinal_columns`（列 → 层级的字典）和 `continuous_columns`。

```yaml
benchmark:
  generators:
    - name: "shuffle"
      params: {}
```

## 添加报告格式

报告器实现 `render(run_summary, report_spec)`，并写入 `report_spec.output_dir`：

```python
import json
from pathlib import Path
from metis.infrastructure.reporting.registry import register_reporter


class ScoresOnlyReporter:
    def render(self, run_summary, report_spec) -> None:
        keys = ("composite_score", "fidelity_score", "utility_score", "privacy_score")
        scores = {k: run_summary.aggregates.get(k) for k in keys}
        Path(report_spec.output_dir, "scores.json").write_text(json.dumps(scores, indent=2))


register_reporter("scores", ScoresOnlyReporter)
```

```yaml
report:
  formats: ["json", "scores"]
  output_dir: "reports/run"
```

## 添加规则函数

`derived` 规则根据其他列计算期望值。可以注册自己的函数：

```python
import numpy as np
from metis.infrastructure.constraints import register_function

register_function("bmi", lambda weight, height_m: weight / np.square(height_m))
```

```yaml
data:
  constraints:
    rules:
      - derived: {column: bmi, inputs: [weight, height_m], function: bmi, rtol: 0.01}
```

## 替换流水线步骤

`Orchestrator` 通过构造函数参数接收每个步骤：`loader`、`preprocessor`、`validator`、`calibrator`、`evaluator`、`aggregator`、`reporter` 和 `metric_registry`。每个步骤都必须满足 `metis/domain/contracts.py` 中对应的 Protocol。
