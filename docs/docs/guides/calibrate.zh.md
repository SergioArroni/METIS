# 校准

校准针对每张真实表测量一次每个保真度和隐私指标的两个锚点，同时判断目标列是否为效用提供了信号。方法见[校准](../concepts/calibration.md)。本页介绍如何运行它。

## 运行

```bash
metis calibrate --config config.yaml
metis calibrate --config config.yaml --iterations 20     # 覆盖 n_iterations
```

`python -m metis.calibrate --config config.yaml` 的作用相同。该命令：

1. 按指定分隔符读取 `data.real`，去掉 `id` 列，不做类型转换；
2. 为 `metrics` 中的指标（仅保真度和隐私）运行 `n_iterations` 次上参照和下参照；
3. 存在 `data.target` 时，探测效用信号；
4. 把边界缓存为 JSON，并打印摘要：每个指标一行，列出其锚点，以及 `ok` 或被排除的原因。

文件中必须有 `data.synthetic`，但可以是 `"None"`。合成表不会被使用。

## 配置

```yaml
calibration:
  n_iterations: 10          # 每个参照的迭代次数（默认 10）
  sample_percentage: 100.0  # 用于确定各部分大小的真实表比例（默认 100）
  base_seed: 42             # 默认：reproducibility.seed，其次为 42
  n_jobs: 1
  force: false              # true：忽略缓存，重新校准
  cache_dir: "metis/calibrate/cache"
  # bounds_file: "path/to/bounds.json"   # 加载这些边界，跳过缓存
  # enabled: false                       # 不校准直接评估
```

| 键 | 默认值 | 作用 |
|---|---|---|
| `n_iterations` | 10 | 每个参照的迭代次数。迭代越多，对每个参照的均值和离散程度的估计越稳定，开销线性增长。 |
| `sample_percentage` | 100.0 | 把未见部分的大小 `m` 限制在 `n · pct / 100` 以内（同时不超过 `0.2·n`） |
| `base_seed` | `reproducibility.seed` | 校准划分使用 `base_seed + 1000 + i` |
| `force` | `false` | 即使存在有效缓存也重新校准 |
| `cache_dir` | `metis/calibrate/cache` | 边界的缓存位置 |
| `bounds_file` | 无 | 加载指定的边界文件，不查询缓存。 |
| `enabled` | （存在该部分时开启） | `false` 跳过校准 |
| `mode` | 无 | `default` 也会跳过校准 |

## `evaluate` 何时校准

当配置中有非空的 `calibration` 部分时，`metis evaluate` 会自行校准。它先查找有效的缓存文件，只有没有匹配的缓存时才计算新边界。先运行 `metis calibrate` 可以在评估前查看锚点和被排除的指标。

以下任一项变化都会使缓存失效：

- 真实表；
- 指标列表、`schema`、`task_type`、`target`、`evaluation.metric_params`、`evaluation.ml_efficiency_config`、`aggregation.weights`、`aggregation.risk_aversion` 或数据划分；
- `n_iterations`、样本大小或基础种子。

## 从 Python 使用

`Evaluator.evaluate` 没有配置文件路径，因此无法自动找到缓存。需要直接指定文件：

```python
config["calibration"] = {"bounds_file": "metis/calibrate/cache/bounds_<dataset>_calibration_<key>_<YYYYMMDD>.json"}
summary = Evaluator().evaluate(real, synth, config, holdout=holdout)
```

或者直接使用校准器：

```python
from metis.calibrate import CalibrationBounds

bounds = CalibrationBounds.load("path/to/bounds.json")
bounds.get_bounds("fidelity.ks")          # (lower, upper)
bounds.is_calibratable("privacy.dcr")     # 被排除时为 False
bounds.exclusion_reason("privacy.dcr")
print(bounds.get_summary())
```

## 解读摘要

```text
FIDELITY:
  fidelity.ks: [<lower> ± <sd>, <upper> ± <sd>] ok
  fidelity.kl: [...] excluded: range < 5×noise (range ..., noise ...)
PRIVACY:
  privacy.mia: [...] ok
UTILITY SIGNAL: applicable (TTR gain ..., threshold ..., 20 half-samples)
```

| 原因 | 含义 | 处理方式 |
|---|---|---|
| `range < 5×noise` | 在这个数据量下，该指标无法把噪声或副本与真实数据区分开 | 接受排除，或在更大的真实表上校准 |
| `upper reference not above the lower one` | 在这张表上，该指标无法区分两个参照 | 无需处理：它会被搁置 |
| `a reference has no finite value` | 该指标在参照中不适用，例如没有对应类型的列 | 无需处理 |
| `UTILITY SIGNAL: not applicable` | 在这个数据量下，特征对目标的预测能力没有超出抽样噪声 | 这张表的效用为 `not_applicable` |

!!! tip "数据量"
    锚点在 `m` 行的部分上测量（默认是真实表的 20 %）。请评估大小相近的合成表。如果被比较的表超过 1.25 × `m`，运行时会警告校准后的分数偏乐观。
