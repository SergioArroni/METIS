# 聚合

校准之后，METIS 沿着[分类体系](taxonomy.md)逐层合并指标值。每一层聚合的是**下一层的分数**，而不是原始指标值。因此，无论一个类别包含多少指标，它的权重都相同。

| 层级 | 从 → 到 | 算子 |
|---|---|---|
| L1 | 指标 → 子类别 | 均值 |
| L2 | 子类别 → 类别 | 均值 |
| L3 | 类别 → 维度 | `ssd` |
| L4 | 维度 → 总分 | `ssd` |

这些算子在 METIS 中是**固定的**（`metis/application/aggregator.py`）：

- **L1 和 L2 用均值。** 一个子类别中的指标测量的是同一件事。如果取其中少数几个的中位数，就会忽略只有部分指标能看到的缺陷。
- **L3 和 L4 用 SSD。** 维度和类别测量的是不同的东西。其中一个的失败不能被平均掉。

直接列在类别下的指标（`utility.log_loss`、`privacy.differential_privacy`）在 L1 自成一组。

## `ssd` 算子

`ssd` 是具有常数绝对风险厌恶系数 λ 的指数效用函数的确定性等价。它与二阶随机占优一致：

```text
ssd(x₁…xₙ) = −(1/λ) · ln( mean( e^(−λ·xᵢ) ) )
```

结果介于输入的最小值和均值之间。λ → 0 时等于均值。λ 越大，结果越接近最差值。METIS 使用 **λ = 3**（`metis/infrastructure/metrics/aggregation/stochastic_dominance.py` 中的 `DEFAULT_RISK_AVERSION`）。这个取值能让一个维度完全失败的表排在三个维度都平庸的表之后，同时总分也不会完全塌缩到最差的那个维度上。

```yaml
aggregation:
  risk_aversion: 3        # λ，必须为正数
```

## 权重 { #weights }

`aggregation.weights` 可以为分类体系中的任意节点设置权重。权重**只相对于该节点的兄弟节点**（默认为 1）：

```yaml
aggregation:
  weights:
    utility: 2                         # 一个维度，在总分中
    fidelity.conditional: 2            # 一个类别，在 fidelity 中
    fidelity.marginal.tails: 3         # 一个子类别，在 marginal 中
    fidelity.ks: 0                     # 一个指标，在其子类别中（0 = 排除）
```

| 键 | 节点 |
|---|---|
| `fidelity`、`utility`、`privacy` | 维度 |
| `fidelity.marginal` | 类别 |
| `fidelity.marginal.tails` | 子类别 |
| `fidelity.ks` 或 `fidelity.marginal.tails.ks` | 指标 |

- 权重为 0 表示排除该节点。所有子节点都被排除的节点没有分数。
- 权重不相等时，均值变为加权均值，`ssd` 在期望内部使用归一化为和为 1 的权重。
- 未知键、同一节点出现两次（例如 `fidelity.ks` 和 `fidelity.marginal.tails.ks`），以及负值或非数值，都会抛出 `ValueError`，并列出有效的键。
- 这里的 `utility.ml_efficiency` 指的是**类别**。同名指标是 `utility.ml_efficiency.aggregate.ml_efficiency`。
- 直接位于类别下的指标用其 id（`utility.log_loss`）或 `<dimension>.<category>.<name>`（`utility.probabilistic.log_loss`）命名。

## 哪些进入，哪些不进入

- 状态为 `not_applicable` 的指标不进入。例如：没有对应类型的列、隐私没有留出集、效用没有目标变量、被校准排除。它们列在 `<dimension>_not_applicable` 中。
- **失败**的指标（`error`、非有限值）也不进入。它们列在 `<dimension>_failed_metrics` 中，同时 `<dimension>_complete` 被设为 `false`，从而标记出由较少指标得出的分数。
- 没有有限分数的维度不进入总分。`composite_families` 列出进入总分的维度。
- 领域规则从不进入任何分数。见[领域规则](domain-rules.md)。

## 输出

`summary.aggregates`（以及 `summary.json` 中的 `scores`）包含：

| 键 | 内容 |
|---|---|
| `composite_score` | L4 |
| `fidelity_score`、`utility_score`、`privacy_score` | L3 |
| `<dimension>_score_raw` | 校准前的 L3（仅在已校准时） |
| `hierarchy` | 每个类别和子类别的分数，包括计数、指标列表、实际使用的权重和失败的指标（`summary.json` 中为 `hierarchy_breakdown`） |
| `calibrated_metrics`、`calibration_excluded`、`calibration_missing`、`calibration_errors`、`calibration_warnings` | 见[校准](calibration.md) |
| `composite_score_calibrated` | 若某个指标的校准抛出错误则为 `false` |
| `composite_weights` | 维度权重（如果设置了） |

