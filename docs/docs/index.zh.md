# METIS

METIS 将**合成表格数据**与其所模仿的真实表进行对比评估。它衡量三个维度：**保真度**、**效用**和**隐私**。它还会报告合成行是否遵守你声明的**领域规则**。

```bash
pip install metis-val
metis infer-schema data/real/train.csv      # 生成列类型草稿
metis calibrate --config config.yaml        # 为这张真实表计算锚点
metis evaluate  --config config.yaml        # 得分与报告
```

## 一次运行会得到什么

| 输出 | 位置 | 含义 |
|---|---|---|
| `composite_score` | `summary.json`, `summary.md` | 用风险规避算子合并保真度、效用和隐私得到的总分 |
| `fidelity_score`, `utility_score`, `privacy_score` | 同上 | 每个维度一个得分，取值 [0, 1]，1 为最优 |
| `hierarchy` | `summary.json` (`hierarchy_breakdown`) | 每个类别和子类别的得分 |
| 各指标的值 | `all_metrics.json` | 每个指标经协调后的值，以及详情（按列或列对的原始值、原因） |
| `calibrated_metrics` | `summary.json` | 每个已校准指标在校准后的值 |
| `calibration_warnings` | `summary.json`, CLI 输出 | 远低于另一份真实样本得分的指标 |
| `constraints` | `summary.json` | 违反每条领域规则的合成行比例，附 95 % 区间 |

## METIS 如何打分

1. **类型划分。** 每一列属于五种类型之一：`nominal`、`ordinal`、`continuous`、`discrete` 或 `id`。见[类型与模式](concepts/types-and-schema.md)。
2. **协调。** 每个指标把原始值映射到 [0, 1]，1 为最优。见[协调](concepts/harmonization.md)。
3. **校准。** 保真度和隐私指标按指标逐个重新缩放，缩放区间由在真实表上测得的两个经验锚点确定。一份未见过的真实样本得 1 分。噪声或完全复制得 0 分。见[校准](concepts/calibration.md)。
4. **聚合。** 指标依次合并为子类别、类别、维度和总分。算子是固定的：下面两层取均值，上面两层取二阶随机占优的确定性等价值。见[聚合](concepts/aggregation.md)。
5. **领域规则。** 逐行检查，并与得分分开报告。见[领域规则](concepts/domain-rules.md)。

!!! info "留出集"
    基于数据集的隐私指标会将生成器的训练行与它从未见过的真实行进行比较。请把这份**留出集**（holdout）提供给 METIS（YAML 中为 `data.holdout`，Python 中为 `holdout=`）。没有它，这八个指标不适用。

## 三个维度

| 维度 | 类别 |
|---|---|
| 保真度 | global, marginal, conditional |
| 效用 | ml_efficiency, probabilistic |
| 隐私 | dataset_based, mechanism_based |

完整列表见[指标](reference/metrics.md)。

## 下一步

- [安装](getting-started/installation.md)
- [快速开始](getting-started/quickstart.md)：用五条命令从 CSV 得到报告
- [配置](getting-started/configuration.md)：逐项讲解一份完整的 YAML

方法在 METIS 论文（撰写中）中有详细描述。源代码位于 [github.com/SergioArroni/METIS](https://github.com/SergioArroni/METIS)，采用 MIT 许可证。
