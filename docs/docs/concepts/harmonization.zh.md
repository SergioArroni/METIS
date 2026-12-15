# 协调

各个指标的“语言”不同。KS 是 [0, 1] 内的距离，Wasserstein 的单位与列相同，Cramér's V 是关联度，攻击则产生一个 ε。**协调**在其他任何处理之前，先把每个指标映射到同一个尺度：

> **[0, 1]，1 为最佳值。**

协调后的值仍然是*绝对*读数。单看它，无法判断 0.8 对这张表来说算不算好。这是[校准](calibration.md)的任务：它在真实表上测得的两个锚点之间，对每个保真度和隐私指标重新缩放。

```text
raw value ──► harmonized value [0, 1] ──► calibrated value [0, 1] ──► aggregation
            (this page)                  (fidelity, privacy)
```

## 保真度

保真度指标**按列**（边缘）、**按列对**（条件）或**在整张表上**（全局）计算。

1. **无量纲的原始值。** 以列的单位度量的指标先转成无量纲。Wasserstein 除以真实列的标准差，KDE 积分平方误差乘以该标准差。尺度差值相对于真实数据的离散程度：`delta_mean` 使用真实标准差，`delta_median` 使用真实 IQR。
2. **协调。** 应用该指标类型对应的函数（见下表）。
3. **均值。** 指标值是所有有效列或列对上的均值。没有适用列的指标为 `not_applicable`。所有列都计算失败的指标为错误（NaN，并带 `details["error"]`）。两者都不会被静默当作 0。

条件指标比较在两张表上测得的关联度。每个列对贡献差值 `|real − synthetic|`，再按距离进行协调。

| 类型 | 公式 | 使用者 |
|---|---|---|
| 有界距离 | `1 − x` | `ks`、`anderson_darling`、`hellinger`、`delta_exceedance`、`tvd`、`js`、`gini_delta`、`energy_distance`，以及 `pearson`、`spearman`、`dcor`、`eta_squared`、`point_biserial`、`kruskal_epsilon`、`cramers_v`、`theils_u`、`chi2_stat` 的列对差值 |
| 无界距离 | `exp(−x / scale)` | `wasserstein`（scale 0.5）、`kde_ise`（0.1）、`mmd`（0.1）、`kl`（1.0）、`psi`（0.25）、`mi` 列对差值（1.0） |
| 差值 | `1 / (1 + abs(x))` | `delta_mean`、`delta_median`、`delta_iqr`、`delta_mad`、`cohens_d`、`entropy_delta` |
| 相似度 | `clip(x, 0, 1)` | `discriminator`（`2·(1 − AUC)`）、`correlation_matrix`、`outliers_coverage` |

映射是 `metis/shared/normalization.py` 中的 `METRIC_NORMALIZATION_MAP`。有几个指标的设计使其原始值本身就在 [0, 1] 内：

- `energy_distance` 使用能量系数 `H = E(P,Q) / (2·E‖X−Y‖)`，它不会随列数增加而增长。
- `anderson_darling` 使用偏差校正后的差异度除以其最大值。
- `chi2_stat` 使用偏差校正后的 Cramér's V 平方。
- `discriminator` 使用 CatBoost 分类器在 3 折交叉验证中区分真实行与合成行的 `2·(1 − AUC)`。

## 隐私

每个隐私指标自行计算 [0, 1] 内的分数（1 = 最隐私），且**相对于一个对照组**。对照组是生成器从未见过的真实行，即留出集：

| 指标 | 分数 |
|---|---|
| `mia`、`inference_attack`、`record_linkage` | `e^(−ε̂)`。ε̂ 是攻击的 `log(TPR/FPR)` 的置信下界，在低假阳性率下审计，以留出集作为非成员。 |
| `k_anonymity`、`l_diversity`、`t_closeness` | `1 − excess risk`。即攻击在训练行上的成功率高出其在留出行上成功率的部分。 |
| `dcr` | `1 − risk`。风险是最近真实行为训练行的合成行比例，高出无记忆情况下预期比例的部分。 |
| `nnaa` | `1 − clip(loss / 0.5, 0, 1)`。损失是针对留出集的最近邻对抗准确率减去针对训练行的最近邻对抗准确率。 |
| `differential_privacy` | 声明的 ε 的 `exp(−ε/2)`。当 δ ≥ 1/n 时为 0。 |

各指标的定义见[指标](../reference/metrics.md#privacy)。

## 效用 { #utility }

效用在**绝对尺度**上协调，不做校准。0 表示忽略特征的模型，1 表示在另一份同样大小的真实样本上训练的模型。设 `m` 为宏平均 one-vs-rest ROC AUC（分类）、MAE（回归）或二次加权 kappa（有序目标），`m0` 为不使用特征的最佳模型：

```text
gain(x)   = x − m0          (classification)      m0 − x   (regression)
utility_s = clip((g_TTR − l − |gain(m_s) − g_TTR|) / (u − l), 0, 1)
l = z·σ     u = g_TTR − z·√2·σ     z = 1.645
```

这里 σ 是 TTR 增益的抽样噪声，通过在真实训练行的半样本上重新拟合 TTR 来估计。该尺度是**对称的**：高于真实基线和低于真实基线的代价相同。与 TTR 相差在 `z·√2·σ` 以内时得 1 分。如果真实表在当前数据量下没有可测量的信号（TTR 增益 ≤ 3·√2·σ），效用为 `not_applicable`。见[指标](../reference/metrics.md#utility)。

## 报告中的原始值

`all_metrics.json` 在 `details` 中为每个指标保存按列或按列对的原始值和协调值。本次运行的 `<dimension>_score_raw` 聚合项是校准前的维度分数。
