# 快速入门

本页从一份真实 CSV 和一份合成 CSV 出发，最终得到带分数的报告。示例使用 `metis/configs/config_cardio.yaml` 中的心血管疾病（Cardiovascular Disease）表。

你需要三张列相同的表：

| 表 | 说明 |
|---|---|
| `train.csv` | 生成器训练时使用的真实行 |
| `synth.csv` | 待评估的合成行 |
| `holdout.csv` | 来自同一总体、生成器**从未见过**的真实行 |

!!! tip "提示"
    如果生成器由你自己训练，请在训练前留出留出集。METIS 在基准测试和校准中按 60/20/20（训练集 / 留出集 / 未见集）划分。大小相近的留出集效果就很好。

!!! note "表的大小"
    校准锚点在占真实表 20 % 的部分上测量。如果被比较的表超过这个大小的 1.25 倍（例如合成表和 `train.csv` 一样大），运行时会警告校准后的分数偏乐观。合成表的大小与留出集相近即可避免这一问题。

## 1. 安装

```bash
pip install metis-val
```

## 2. 生成模式草稿

```bash
metis infer-schema data/real/train.csv > schema.yaml
```

METIS 读取 CSV，为每一列推荐一个类型，并把理由和疑问写成 YAML 注释：

```yaml
schema:
  # <column>: <为什么判定为该类型，以及存在的疑问>
  <column>: {type: continuous}
  # <column>: <...>
  <column>: {type: nominal}
  <column>: {type: discrete, step: 1.0}
  ...
```

请检查结果。推断从不建议 `ordinal`，因为层级的顺序无法从取值中读出。ordinal 列需要你自己声明。见[类型与模式](../concepts/types-and-schema.md)。

## 3. 编写配置

```yaml title="config.yaml"
data:
  real: "data/real/train.csv"
  synthetic: "data/synth/synth.csv"
  holdout: "data/real/holdout.csv"
  target: "cardio"
  task_type: "classification"
  schema:
    age: continuous
    gender: nominal
    height: {type: discrete, step: 1}
    weight: continuous
    ap_hi: {type: discrete, step: 1}
    ap_lo: {type: discrete, step: 1}
    cholesterol: {type: ordinal, levels: [1, 2, 3]}
    gluc: {type: ordinal, levels: [1, 2, 3]}
    smoke: nominal
    alco: nominal
    active: nominal
    cardio: nominal
  constraints:
    rules:
      - compare: {left: ap_lo, op: "<=", right: ap_hi}

metrics:
  - "fidelity.global"
  - "fidelity.marginal"
  - "fidelity.conditional"
  - "utility.tstr"
  - "utility.log_loss"
  - "privacy.dataset_based"

reproducibility:
  seed: 42

calibration:
  n_iterations: 10

report:
  formats: ["json", "md"]
  output_dir: "reports/cardio"
```

## 4. 校准

```bash
metis calibrate --config config.yaml
```

METIS 在真实表上为每个保真度和隐私指标测量两个锚点并缓存，同时一次性判断目标列是否为效用提供了信号。在 `evaluate` 之前运行它是可选的：配置中有 `calibration` 部分时，`evaluate` 第一次运行就会自动校准。单独运行可以让你先检查锚点。见[校准](../guides/calibrate.md)。

## 5. 评估

```bash
metis evaluate --config config.yaml
```

```text
Evaluation complete — composite score: <composite>
Warning: <metric id> is <z> sd below another real sample
```

只有 `calibration_warnings` 中列出的指标才会出现警告行（见[校准](../concepts/calibration.md#per-metric-warning)）。报告写入 `reports/cardio/`：`summary.json`、`all_metrics.json` 和 `summary.md`。如何解读见[评估](../guides/evaluate.md)。

## 6. 用 Python 完成同样的工作

```python
import pandas as pd
from metis import Evaluator

real = pd.read_csv("data/real/train.csv")
synth = pd.read_csv("data/synth/synth.csv")
holdout = pd.read_csv("data/real/holdout.csv")

config = {
    "data": {
        "target": "cardio",
        "task_type": "classification",
        "schema": {
            "age": "continuous",
            "gender": "nominal",
            "height": {"type": "discrete", "step": 1},
            "weight": "continuous",
            "ap_hi": {"type": "discrete", "step": 1},
            "ap_lo": {"type": "discrete", "step": 1},
            "cholesterol": {"type": "ordinal", "levels": [1, 2, 3]},
            "gluc": {"type": "ordinal", "levels": [1, 2, 3]},
            "smoke": "nominal",
            "alco": "nominal",
            "active": "nominal",
            "cardio": "nominal",
        },
    },
    "metrics": ["fidelity", "utility.tstr", "utility.log_loss", "privacy.dataset_based"],
    # `metis calibrate` 缓存的边界（其日志中给出文件名）。
    "calibration": {
        "bounds_file": "metis/calibrate/cache/bounds_train_calibration_<key>_<YYYYMMDD>.json"
    },
}

ev = Evaluator()
summary = ev.evaluate(real, synth, config, holdout=holdout)

print(summary.aggregates["composite_score"])
print(summary.aggregates["fidelity_score"], summary.aggregates["privacy_score"])
print(summary.aggregates.get("calibration_warnings", {}))
```

!!! warning "从 Python 校准"
    `Evaluator.evaluate` 没有配置文件路径，因此不能自行运行校准，也找不到缓存的校准结果。传入 `calibration.bounds_file` 时它会使用该文件。不传时，分数经过协调但**未经校准**。见 [Python SDK](../reference/sdk.md)。

!!! warning "留出集"
    不传 `holdout=` 时，`Evaluator.evaluate` 会发出 `MissingHoldoutWarning`，8 个基于数据集的隐私指标都返回 `not_applicable`。
