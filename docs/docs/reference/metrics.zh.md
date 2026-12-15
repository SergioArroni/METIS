# 指标

METIS 的全部指标，按[分类体系](../concepts/taxonomy.md)分组列出。共 47 个：保真度 32 个，效用 6 个，隐私 9 个。所有值都统一到 [0, 1]，1 为最优（见[协调](../concepts/harmonization.md)）。构造函数参数写在 `evaluation.metric_params` 中。

METIS 与常见公式不同之处的精确定义，见[指标定义 PDF](https://github.com/SergioArroni/METIS/blob/main/docs/metric-definitions/metric_definitions.pdf)（[西班牙语版](https://github.com/SergioArroni/METIS/blob/main/docs/metric-definitions/metric_definitions_es.pdf)）。

**列**一栏说明指标读取哪种视图：

- **num**：`continuous`、`discrete`、`ordinal` 的秩，以及以秒表示的日期；
- **cat**：`nominal` 以及 `ordinal` 的水平；
- **all**：两者都读。

## 保真度

### `fidelity.global`：记录整体

| Id | 子类别 | 衡量内容 | 列 | 参数 |
|---|---|---|---|---|
| `fidelity.mmd` | distances | 基于核函数的最大均值差异（MMD），无偏估计量 | num | `kernel` (`rbf`), `gamma`, `max_samples` (2000) |
| `fidelity.energy_distance` | distances | 能量系数 `E(P,Q) / (2·E‖X−Y‖)`，当且仅当两个分布相同时为 0 | num | `max_samples` (2000), `alpha` (1.0) |
| `fidelity.discriminator` | detection | 分类器双样本检验：用 CatBoost 区分真实行与合成行，3 折 ROC AUC，得分为 `2·(1 − AUC)` | all | `max_samples` (5000) |

### `fidelity.marginal`：逐列

| Id | 子类别 | 衡量内容 | 列 | 参数 |
|---|---|---|---|---|
| `fidelity.ks` | tails | Kolmogorov–Smirnov 统计量 | num | 无 |
| `fidelity.wasserstein` | tails | 推土机距离（Earth mover's distance）除以真实列的标准差 | num | 无 |
| `fidelity.anderson_darling` | tails | 经偏差校正的 Anderson–Darling 差异除以其最大值（对尾部加权） | num | 无 |
| `fidelity.hellinger` | tails | 在真实列分位数分箱上的 Hellinger 距离 | num | `n_bins` (10) |
| `fidelity.kde_ise` | tails | 标准化后密度的 KDE 之间的积分平方误差 | num | 无 |
| `fidelity.delta_exceedance` | tails | 在真实数据第 1/5/10 和 90/95/99 百分位处超越概率的差值 | num | 无 |
| `fidelity.outliers_coverage` | tails | 取值范围、离群值和密度覆盖度的组合 | num | `outlier_method` (`iqr`), `iqr_factor` (1.5), `zscore_threshold` (3.0) |
| `fidelity.delta_mean` | scales | `abs(mean_r − mean_s) / sd_r` | num | 无 |
| `fidelity.delta_median` | scales | `abs(median_r − median_s) / IQR_r` | num | 无 |
| `fidelity.delta_iqr` | scales | IQR 的相对差 | num | 无 |
| `fidelity.delta_mad` | scales | 中位数绝对偏差的相对差 | num | 无 |
| `fidelity.cohens_d` | scales | 使用合并标准差的标准化均值差 | num | 无 |
| `fidelity.tvd` | coverage | 总变差距离（连续列在真实数据分位数分箱上计算） | all | `n_bins` (10) |
| `fidelity.js` | coverage | Jensen–Shannon 距离 | all | `n_bins` (10) |
| `fidelity.kl` | coverage | Kullback–Leibler 散度 KL(real ‖ synthetic)，截断上限为 10 | all | 无 |
| `fidelity.psi` | coverage | 在真实数据十分位上计算的群体稳定性指数（PSI），截断上限为 10 | all | 无 |
| `fidelity.entropy_delta` | coverage | 香农熵的相对差 | all | `n_bins` (50) |
| `fidelity.gini_delta` | coverage | 基尼系数的差值 | num | 无 |

### `fidelity.conditional`：列对

每个列对贡献 `abs(association_real − association_synthetic)`。指标取所有列对的均值。

| Id | 子类别 | 关联度量 | 参数 |
|---|---|---|---|
| `fidelity.pearson` | num_num | Pearson 相关系数 | 无 |
| `fidelity.spearman` | num_num | Spearman 秩相关系数 | 无 |
| `fidelity.dcor` | num_num | 经偏差校正的距离相关系数 | 无 |
| `fidelity.mi` | num_num | 互信息 | `bins` (10) |
| `fidelity.correlation_matrix` | num_num | 整个相关矩阵的相似度（Frobenius、谱范数、RV） | `method` (`combined`), `rv_alpha` (0.05) |
| `fidelity.eta_squared` | num_cat | η²（类别解释的方差比例） | 无 |
| `fidelity.point_biserial` | num_cat | 点二列相关系数（仅限二值类别列） | 无 |
| `fidelity.kruskal_epsilon` | num_cat | Kruskal–Wallis ε² | 无 |
| `fidelity.cramers_v` | cat_cat | Cramér's V | 无 |
| `fidelity.theils_u` | cat_cat | Theil's U，每个列对的两个方向都计算 | 无 |
| `fidelity.chi2_stat` | cat_cat | 经偏差校正的 Cramér's V 的平方 | 无 |

## 效用 { #utility }

效用需要 `data.target`。模型为**使用默认参数的 CatBoost**，并在训练行中划出一部分作验证集做早停。不做超参数搜索。水平数不超过 10 的类别列使用 one-hot 编码。每种策略在 `n_splits` 次重复的 80/20 划分上打分（默认 5 次）。如果提供了留出集，它就是在真实数据上测试的那些策略的测试集。

任务指标 `m` 为：

- 分类任务：宏平均的一对其余（one-vs-rest）ROC AUC；
- 回归任务：MAE；
- 有序目标：二次加权 kappa。

得分采用[协调](../concepts/harmonization.md#utility)中描述的绝对尺度。1 表示与另一份同样大小的真实样本一样有用，0 表示不比忽略特征更好。如果真实表在其样本量下没有可测量的信号，效用为 `not_applicable`。

| Id | 类别 / 子类别 | 训练 → 测试 | 说明什么 |
|---|---|---|---|
| `utility.tstr` | ml_efficiency / standalone | 合成 → 真实 | 合成表能否**替代**真实训练数据？ |
| `utility.tts` | ml_efficiency / standalone | 合成 → 合成 | 合成表本身的可学习程度 |
| `utility.trts` | ml_efficiency / standalone | 真实 → 合成 | 合成行是否遵循真实数据中的关系 |
| `utility.ttrs` | ml_efficiency / standalone | 真实 + 合成 → 真实 | 作为数据增强的价值（无用的合成表得分仍接近 TTR） |
| `utility.ml_efficiency` | ml_efficiency / aggregate | — | 所选策略的均值，默认**只用 TSTR** |
| `utility.log_loss` | probabilistic | 合成 → 真实 | 以 log-loss 计分的 TSTR：模型对正确标签是否*有把握*？仅适用于单个名义或二值目标。 |

基线始终是 TTR（真实 → 真实），只计算一次，所有策略共用。效用选项写在 `evaluation.ml_efficiency_config` 中：

| 键 | 默认值 | 含义 |
|---|---|---|
| `strategies` | `[tstr]` | `utility.ml_efficiency` 取平均的策略（`tstr`、`tts`、`trts`、`ttrs`） |
| `n_splits` | 5 | 每种策略的训练/测试划分次数 |
| `n_runs` | 1 | 每次划分训练的模型数 |
| `thread_count` | CatBoost 默认值 | CatBoost 线程数（`-1` 或 ≥ 1） |
| `cache_ttr` | `true` | 将 TTR 的拟合结果保存在进程级缓存中，之后针对同一真实表的评估会复用 |

## 隐私 { #privacy }

隐私得分为 1 表示“泄露不超过一份独立样本”，为 0 表示“与直接复制一样糟糕”。所有基于数据集的指标都将训练行（成员）与**留出集**（非成员）进行比较。**没有留出集时，这八个指标为 `not_applicable`。**

### `privacy.dataset_based.attacks`

每种攻击都在尾部进行审计。ε̂ 是 `max_t log(TPR(t) / FPR(t))` 的 95 % 置信下界，阈值在留出集上确定，得分为 `e^(−ε̂)`。即使平均情况下的 AUC 几乎不变，少数被记住的记录也会拉低得分。

| Id | 攻击 | 参数 |
|---|---|---|
| `privacy.mia` | 成员推断：一条记录距合成表比距其他真实记录近多少 | `max_records` (5000), `min_records` (10) |
| `privacy.inference_attack` | 属性推断：根据其余列上最接近的合成记录猜测敏感值 | `sensitive_columns`（默认：目标列）, `n_bins` (5) |
| `privacy.record_linkage` | 基于准标识符的链接：某条合成记录是否与某条训练记录匹配得异常好？ | `linking_columns`（默认：除目标列外的所有列）, `reference_quantile` (0.5), `distance_threshold` |

### `privacy.dataset_based.syntactic`

k-匿名、l-多样性和 t-接近性被当作**针对发布的合成表的攻击**来评估，并以留出集为参照。得分为 `1 − max(0, (rate − baseline) / (1 − baseline))`。数值型准标识符被泛化为 `n_bins` 个分位数分箱。目标列从不作为准标识符。

| Id | 当受害者所在的合成等价类……时攻击成功 | 参数 |
|---|---|---|
| `privacy.k_anonymity` | 记录数少于 `target_k` | `quasi_identifiers`, `target_k` (5), `n_bins` (5) |
| `privacy.l_diversity` | 敏感值个数少于 `target_l`，且其众数就是受害者的值 | `quasi_identifiers`, `sensitive_columns`（默认：目标列）, `target_l` (3), `n_bins` (5) |
| `privacy.t_closeness` | 与全局敏感分布的距离（EMD）大于 `threshold_t`，且偏向受害者的值 | `quasi_identifiers`, `sensitive_column(s)`（默认：目标列）, `threshold_t` (0.2), `n_bins` (5) |

### `privacy.dataset_based.empirical_similarity`

从平均情况看接近程度：

| Id | 得分 | 参数 |
|---|---|---|
| `privacy.dcr` | 对每条合成记录，与它最近的真实记录是训练记录还是留出记录？风险 = 超出无记忆情况下预期比例的那部分比例。得分 = `1 − risk`。 | `columns` |
| `privacy.nnaa` | 针对留出集的最近邻对抗准确率减去针对训练行的最近邻对抗准确率。得分 = `1 − clip(loss / 0.5, 0, 1)`。 | `exclude_self` (`true`) |

距离使用一套共享的混合类型编码：

- 数值列按真实数据做 z-score 标准化，并附带缺失指示变量；
- 类别列做 one-hot 编码，并加权使一次不匹配的代价为 1；
- 有序列使用 Gower 秩距离。

### `privacy.mechanism_based`

| Id | 得分 | 参数 |
|---|---|---|
| `privacy.differential_privacy` | 声明预算的 `exp(−ε/2)`，该预算被直接信任，不做验证。当 δ ≥ 1/n 时为 0。未配置 ε 且生成器也未报告时，结果为 NaN 并附带错误。 | `epsilon`, `delta`, `verify_empirically` |

## 不在分类体系中的指标

`utility.classification_efficiency` 和 `utility.regression_efficiency` 也已注册。它们是强制指定任务类型的 `utility.ml_efficiency`，不属于任何类别。
