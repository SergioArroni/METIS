# 校准

协调后的值只说明一个指标在它自己的绝对尺度上处于什么位置，并不说明这个值*对这张表*来说好不好。在小表或噪声大的表上，即使换一份真实样本，得分也会明显低于 1。**校准**用在真实表上测得的两个经验参考点，为每个保真度和隐私指标确定 0 和 1：

- **1**：生成器从未见过的真实行能得到的分数；
- **0**：一张毫无价值的表能得到的分数（保真度用噪声，隐私用副本）。

校准**只按指标**进行，从不按类别或维度进行。代码在 `metis/calibrate/core/bounds.py` 和 `metis/shared/anchors.py`。

## 参考点

`n_iterations` 次迭代（默认 10 次）中，每一次都把真实表切成三个互不相交的部分：**train / holdout / unseen**。同一次迭代内的所有评估都使用这三部分：

| 维度 | 上参考点（→ 1） | 下参考点（→ 0） |
|---|---|---|
| 保真度 | 未见过的真实部分对照训练部分进行评估 | 均匀噪声对照训练部分进行评估 |
| 隐私 | 未见过的真实部分对照训练部分进行评估 | 训练行的精确副本对照训练部分进行评估 |
| 效用 | 不校准 | 不校准 |

两个参考点都是**在提供留出集的情况下**测得的，与合成表的评估方式完全相同。没有留出集时，副本和噪声看起来都很“隐私”，得到的边界会颠倒。

**切分。** 默认比例为 60/20/20。三部分分别有 `3m`、`m` 和 `m` 行，其中 `m = min(sample_size, 0.2·n)`，`sample_size = n · sample_percentage / 100`。每个参考点都在大小 `m` 上评估，这也是基准评估合成表时使用的大小。对于分类任务，当每个类别至少有三行时，按目标变量分层切分。切分函数与基准使用的相同（`metis/shared/splits.py`）。校准的种子是 `base_seed + 1000 + i`，因此校准切分不会与任何评估种子重合。

## 锚点

对于下参考点各次迭代结果为 `L`、上参考点各次迭代结果为 `U` 的指标：

```text
lower anchor l = mean(L) + z·sd(L)
upper anchor u = mean(U) − z·sd(U)          z = 1.645 (one-sided 95 %)
calibrated     = clip((s − l) / (u − l), 0, 1)
```

锚点取在每个参考点朝向另一个参考点一侧的单侧 95 % 分位数上。如果取均值，一份独立的真实样本有一半的时间会低于 1，裁剪又会把它的均值拉到 1 以下。使用分位数锚点后，与未见过的真实样本无法区分的表得 1 分，与噪声（或副本）无法区分的表得 0 分。

## 排除

如果一个指标的两个参考点无法区分，它会被**排除**，而不是去放大噪声：

```text
noise = sqrt(sd(L)² + sd(U)²)
excluded if  mean(U) − mean(L) < NOISE_MULTIPLE · noise      (NOISE_MULTIPLE = 5)
```

当上参考点不高于下参考点，或某个参考点没有有限值时，该指标也会被排除。被排除的指标标记为 `not_applicable`，连同原因列在聚合项 `calibration_excluded` 中，不进入任何分数。

## 效用不校准

效用本身已经有绝对尺度。0 表示没有信号的模型，1 表示与在另一份真实样本上训练的模型一样好（见[协调](harmonization.md#utility)）。校准对效用仍做一件事：**对每张真实表只判断一次**，目标变量在当前数据量下是否带有可测量的信号。判断使用 4 次切分 × 5 个半样本，结果（`utility_signal`）与边界一起保存。所有使用这些边界的评估都遵循这一判断，而不是用自己的五个半样本重新判断，因为后者在阈值附近会来回翻转。

## 单指标警告 { #per-metric-warning }

平均值可能掩盖只有某一个指标能看到的缺陷。校准之后，METIS 会把每个已校准指标与它的上参考点比较：

```text
z = (mean(U) − s) / max(sd(U), WARNING_SD_FLOOR)      WARNING_SD_FLOOR = 0.005
```

如果 `z ≥ WARNING_Z = 5`，该指标会以 `{metric_id: z}` 的形式列入 `aggregates["calibration_warnings"]`，按从差到好排序。`metis evaluate` 会打印：

```text
Warning: <metric id> is <z> sd below another real sample
```

这个警告表示该指标比真实抽样噪声所能解释的还要差。它**不改变任何分数**。标准差的下限可以防止一个真实样本几乎不变的指标因为舍入误差而报警。

## 大小警告

锚点是在大小为 `m` 的部分上测得的，而指标值会随行数增加而变好。如果被评估的表大于 `1.25 · m`，本次运行会添加一条警告：校准后的分数偏乐观。这种情况下，请像基准那样评估与校准大小相同的表，或者查看未校准的 `<dimension>_score_raw`。

## 缓存

边界以 JSON 格式缓存在 `calibration.cache_dir` 中（默认 `metis/calibrate/cache`，相对于工作目录）。文件名为 `bounds_<dataset>_calibration_<data>_<config>_<params>_<YYYYMMDD>.json`。只有以下各项全部一致时，才会复用缓存文件：

- **数据**：真实表的指纹。
- **配置**：指标列表、`task_type`、`schema`、协调映射，以及设置了的 `target`、`evaluation.metric_params`、`evaluation.ml_efficiency_config`、`aggregation.weights`、`aggregation.risk_aversion` 和切分。
- **参数**：`n_iterations`、样本大小和 `base_seed`。

`calibration.force: true` 会忽略缓存重新校准。`calibration.bounds_file` 会加载指定文件并跳过查找。


## 修改切分

如果被评估的表不是按 60/20/20 切分的，请设置相应比例，使参考点按同样的方式构建：

```yaml
benchmark:
  split: [0.34, 0.33, 0.33]
```

`benchmark.split` 和 `calibration.split` 是同一个设置。两边各自读取自己的键，缺失时回退到另一个。

!!! warning "警告"
    `calibration.split` 会被读取，但它不在已知键列表中，因此会触发 `UnknownConfigKeyWarning`。`benchmark.split` 会同时设置两者，且不产生警告。
