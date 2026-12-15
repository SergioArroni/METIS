# Taxonomy

METIS 2.0 organizes its metrics in a tree with four levels: dimension (also called family), category, subcategory and metric. The tree is defined in `metis/domain/taxonomy.py`. It serves three purposes:

- **Selection.** Any node can be used as a shorthand in `metrics` (`fidelity.marginal.tails`).
- **Aggregation.** Each level is aggregated from the level below. See [Aggregation](aggregation.md).
- **Weights.** Any node can be weighted in `aggregation.weights`.

Each subcategory groups metrics that measure the same thing, so averaging them makes sense.

## Fidelity

How closely the synthetic table reproduces the real distribution.

| Category | Subcategory | Metrics |
|---|---|---|
| `global`: relations among more than two variables, the record as a whole | `distances` | `mmd`, `energy_distance` |
| | `detection` | `discriminator` |
| `marginal`: each column on its own | `tails` | `ks`, `wasserstein`, `anderson_darling`, `hellinger`, `kde_ise`, `delta_exceedance`, `outliers_coverage` |
| | `scales` | `delta_mean`, `delta_median`, `delta_iqr`, `delta_mad`, `cohens_d` |
| | `coverage` | `tvd`, `js`, `kl`, `psi`, `entropy_delta`, `gini_delta` |
| `conditional`: pairs of columns | `num_num` | `pearson`, `spearman`, `dcor`, `mi`, `correlation_matrix` |
| | `num_cat` | `eta_squared`, `point_biserial`, `kruskal_epsilon` |
| | `cat_cat` | `cramers_v`, `theils_u`, `chi2_stat` |

## Utility

How useful the synthetic table is for training a model of the target. A `data.target` is required.

| Category | Subcategory | Metrics |
|---|---|---|
| `ml_efficiency` | `standalone` | `tts`, `tstr`, `trts`, `ttrs` |
| | `aggregate` | `ml_efficiency` |
| `probabilistic` | (none) | `log_loss` |

## Privacy

How much the synthetic table discloses about the rows the generator was trained on.

| Category | Subcategory | Metrics |
|---|---|---|
| `dataset_based` | `attacks` | `mia`, `inference_attack`, `record_linkage` |
| | `syntactic` | `k_anonymity`, `l_diversity`, `t_closeness` |
| | `empirical_similarity` | `dcr`, `nnaa` |
| `mechanism_based` | (none) | `differential_privacy` |

The three attacks measure the same signal, which is how much closer training rows sit to the synthetic table than holdout rows. They therefore form one subcategory and count as one vote.

## Metric ids and shorthands

A metric id is `<dimension>.<name>`, for example `fidelity.ks` or `privacy.dcr`. In `metrics`, a node path expands to every metric below it:

```yaml
metrics:
  - "fidelity"                              # every fidelity metric
  - "fidelity.conditional"                  # 11 metrics
  - "privacy.dataset_based.attacks"         # mia, inference_attack, record_linkage
  - "utility.tstr"                          # one metric
```

!!! note "`utility.ml_efficiency`"
    In `metrics`, `utility.ml_efficiency` is the **aggregate metric** (TSTR by default). In `aggregation.weights`, the same key names the **category**. To weight the metric there, use its full path `utility.ml_efficiency.aggregate.ml_efficiency`.

Metrics listed directly under a category, such as `utility.log_loss` and `privacy.differential_privacy`, have no subcategory. In the hierarchy output they sit under the category with their `metrics` list.

## Registered but outside the taxonomy

The registry also holds `utility.classification_efficiency` and `utility.regression_efficiency`. They are `utility.ml_efficiency` with the task forced to classification or regression. They belong to no category, so they do not appear in the tree.
