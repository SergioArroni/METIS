# 分类体系

METIS 把指标组织成一棵四层的树：维度（也称族）、类别、子类别和指标。这棵树定义在 `metis/domain/taxonomy.py` 中，有三个用途：

- **选择。** 任何节点都可以在 `metrics` 中作为简写使用（`fidelity.marginal.tails`）。
- **聚合。** 每一层由下一层聚合而来。见[聚合](aggregation.md)。
- **权重。** 任何节点都可以在 `aggregation.weights` 中设置权重。

每个子类别中的指标测量的是同一件事，因此对它们取平均是有意义的。

## 保真度

合成表在多大程度上复现了真实分布。

| 类别 | 子类别 | 指标 |
|---|---|---|
| `global`：两个以上变量之间的关系，以及记录整体 | `distances` | `mmd`、`energy_distance` |
| | `detection` | `discriminator` |
| `marginal`：每一列单独看 | `tails` | `ks`、`wasserstein`、`anderson_darling`、`hellinger`、`kde_ise`、`delta_exceedance`、`outliers_coverage` |
| | `scales` | `delta_mean`、`delta_median`、`delta_iqr`、`delta_mad`、`cohens_d` |
| | `coverage` | `tvd`、`js`、`kl`、`psi`、`entropy_delta`、`gini_delta` |
| `conditional`：列对 | `num_num` | `pearson`、`spearman`、`dcor`、`mi`、`correlation_matrix` |
| | `num_cat` | `eta_squared`、`point_biserial`、`kruskal_epsilon` |
| | `cat_cat` | `cramers_v`、`theils_u`、`chi2_stat` |

## 效用

合成表对训练目标变量的模型有多大用处。需要设置 `data.target`。

| 类别 | 子类别 | 指标 |
|---|---|---|
| `ml_efficiency` | `standalone` | `tts`、`tstr`、`trts`、`ttrs` |
| | `aggregate` | `ml_efficiency` |
| `probabilistic` | （无） | `log_loss` |

## 隐私

合成表泄露了多少关于生成器训练行的信息。

| 类别 | 子类别 | 指标 |
|---|---|---|
| `dataset_based` | `attacks` | `mia`、`inference_attack`、`record_linkage` |
| | `syntactic` | `k_anonymity`、`l_diversity`、`t_closeness` |
| | `empirical_similarity` | `dcr`、`nnaa` |
| `mechanism_based` | （无） | `differential_privacy` |

这三种攻击测量的是同一个信号：训练行比留出行离合成表近多少。因此它们构成一个子类别，只算一票。

## 指标 id 与简写

指标 id 的形式是 `<dimension>.<name>`，例如 `fidelity.ks` 或 `privacy.dcr`。在 `metrics` 中，节点路径会展开为其下的所有指标：

```yaml
metrics:
  - "fidelity"                              # 所有保真度指标
  - "fidelity.conditional"                  # 11 个指标
  - "privacy.dataset_based.attacks"         # mia, inference_attack, record_linkage
  - "utility.tstr"                          # 一个指标
```

!!! note "`utility.ml_efficiency`"
    在 `metrics` 中，`utility.ml_efficiency` 是**聚合指标**（默认为 TSTR）。在 `aggregation.weights` 中，同一个键指的是**类别**。要在那里为该指标设置权重，请使用它的完整路径 `utility.ml_efficiency.aggregate.ml_efficiency`。

直接列在类别下的指标，例如 `utility.log_loss` 和 `privacy.differential_privacy`，没有子类别。在层级输出中，它们位于类别之下，放在该类别的 `metrics` 列表里。

## 已注册但不在分类体系中

注册表中还有 `utility.classification_efficiency` 和 `utility.regression_efficiency`。它们是把任务分别固定为分类或回归的 `utility.ml_efficiency`。它们不属于任何类别，因此不出现在树中。
