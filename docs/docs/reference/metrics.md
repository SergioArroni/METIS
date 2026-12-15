# Metrics

Every metric of METIS 2.0, grouped as in the [taxonomy](../concepts/taxonomy.md). There are 47: 32 of fidelity, 6 of utility and 9 of privacy. All values are harmonized to [0, 1] with 1 as the best value (see [Harmonization](../concepts/harmonization.md)). Constructor arguments go in `evaluation.metric_params`.

The exact definitions, where METIS departs from the usual formula, are in the [metric definitions PDF](https://github.com/SergioArroni/METIS/blob/main/docs/metric-definitions/metric_definitions.pdf) ([Spanish](https://github.com/SergioArroni/METIS/blob/main/docs/metric-definitions/metric_definitions_es.pdf)).

**Columns** says which view the metric reads:

- **num**: `continuous`, `discrete`, the rank of an `ordinal`, and dates in seconds;
- **cat**: `nominal` and the level of an `ordinal`;
- **all**: both.

## Fidelity

### `fidelity.global`: the record as a whole

| Id | Subcategory | What it measures | Columns | Parameters |
|---|---|---|---|---|
| `fidelity.mmd` | distances | Maximum mean discrepancy with a kernel, unbiased estimator | num | `kernel` (`rbf`), `gamma`, `max_samples` (2000) |
| `fidelity.energy_distance` | distances | Energy coefficient `E(P,Q) / (2·E‖X−Y‖)`, 0 iff the distributions are equal | num | `max_samples` (2000), `alpha` (1.0) |
| `fidelity.discriminator` | detection | Classifier two-sample test: CatBoost separating real from synthetic rows, 3-fold ROC AUC, score `2·(1 − AUC)` | all | `max_samples` (5000) |

### `fidelity.marginal`: each column

| Id | Subcategory | What it measures | Columns | Parameters |
|---|---|---|---|---|
| `fidelity.ks` | tails | Kolmogorov–Smirnov statistic | num | none |
| `fidelity.wasserstein` | tails | Earth mover's distance over the real standard deviation | num | none |
| `fidelity.anderson_darling` | tails | Bias-corrected Anderson–Darling discrepancy over its maximum (tail-weighted) | num | none |
| `fidelity.hellinger` | tails | Hellinger distance on the real column's quantile bins | num | `n_bins` (10) |
| `fidelity.kde_ise` | tails | Integrated squared error between KDEs of the standardized densities | num | none |
| `fidelity.delta_exceedance` | tails | Difference in exceedance probabilities at the real 1/5/10 and 90/95/99 percentiles | num | none |
| `fidelity.outliers_coverage` | tails | Range, outlier and density coverage, combined | num | `outlier_method` (`iqr`), `iqr_factor` (1.5), `zscore_threshold` (3.0) |
| `fidelity.delta_mean` | scales | `abs(mean_r − mean_s) / sd_r` | num | none |
| `fidelity.delta_median` | scales | `abs(median_r − median_s) / IQR_r` | num | none |
| `fidelity.delta_iqr` | scales | Relative difference of the IQR | num | none |
| `fidelity.delta_mad` | scales | Relative difference of the median absolute deviation | num | none |
| `fidelity.cohens_d` | scales | Standardized mean difference with pooled standard deviation | num | none |
| `fidelity.tvd` | coverage | Total variation distance (continuous columns on real quantile bins) | all | `n_bins` (10) |
| `fidelity.js` | coverage | Jensen–Shannon distance | all | `n_bins` (10) |
| `fidelity.kl` | coverage | Kullback–Leibler divergence KL(real ‖ synthetic), clipped at 10 | all | none |
| `fidelity.psi` | coverage | Population stability index on the real deciles, clipped at 10 | all | none |
| `fidelity.entropy_delta` | coverage | Relative difference of Shannon entropy | all | `n_bins` (50) |
| `fidelity.gini_delta` | coverage | Difference of the Gini coefficient | num | none |

### `fidelity.conditional`: pairs of columns

Each pair contributes `abs(association_real − association_synthetic)`. The metric is the mean over pairs.

| Id | Subcategory | Association | Parameters |
|---|---|---|---|
| `fidelity.pearson` | num_num | Pearson correlation | none |
| `fidelity.spearman` | num_num | Spearman rank correlation | none |
| `fidelity.dcor` | num_num | Bias-corrected distance correlation | none |
| `fidelity.mi` | num_num | Mutual information | `bins` (10) |
| `fidelity.correlation_matrix` | num_num | Similarity of the whole correlation matrix (Frobenius, spectral, RV) | `method` (`combined`), `rv_alpha` (0.05) |
| `fidelity.eta_squared` | num_cat | η² (variance explained by the category) | none |
| `fidelity.point_biserial` | num_cat | Point-biserial correlation (binary categorical columns only) | none |
| `fidelity.kruskal_epsilon` | num_cat | Kruskal–Wallis ε² | none |
| `fidelity.cramers_v` | cat_cat | Cramér's V | none |
| `fidelity.theils_u` | cat_cat | Theil's U, both directions of every pair | none |
| `fidelity.chi2_stat` | cat_cat | Bias-corrected squared Cramér's V | none |

## Utility

Utility needs `data.target`. The model is **CatBoost with its defaults** and early stopping on a validation slice of the training rows. There is no hyperparameter search. One-hot encoding is used for categoricals with up to 10 levels. Each strategy is scored on `n_splits` repeated 80/20 splits (default 5). When a holdout is given, it is the test set of the strategies tested on real data.

The task metric `m` is:

- the macro one-vs-rest ROC AUC for classification;
- the MAE for regression;
- the quadratic weighted kappa for an ordinal target.

Scores are on the absolute scale described in [Harmonization](../concepts/harmonization.md#utility). 1 means as useful as another real sample of the same size, and 0 means no better than ignoring the features. If the real table has no signal measurable at its size, utility is `not_applicable`.

| Id | Category / subcategory | Train → test | What it tells |
|---|---|---|---|
| `utility.tstr` | ml_efficiency / standalone | synthetic → real | Can the synthetic table **replace** the real training data? |
| `utility.tts` | ml_efficiency / standalone | synthetic → synthetic | How learnable the synthetic table is by itself |
| `utility.trts` | ml_efficiency / standalone | real → synthetic | Whether the synthetic rows follow the real relation |
| `utility.ttrs` | ml_efficiency / standalone | real + synthetic → real | Augmentation value (a useless synthetic table still scores near TTR) |
| `utility.ml_efficiency` | ml_efficiency / aggregate | — | Mean of the selected strategies, **TSTR only** by default |
| `utility.log_loss` | probabilistic | synthetic → real | TSTR scored by log-loss: is the model *sure* of the right labels? Nominal or binary single targets only. |

The baseline is always TTR (real → real), computed once and shared by all strategies. Utility options go in `evaluation.ml_efficiency_config`:

| Key | Default | Meaning |
|---|---|---|
| `strategies` | `[tstr]` | Strategies averaged by `utility.ml_efficiency` (`tstr`, `tts`, `trts`, `ttrs`) |
| `n_splits` | 5 | Train/test splits per strategy |
| `n_runs` | 1 | Models per split |
| `thread_count` | CatBoost default | CatBoost threads (`-1` or ≥ 1) |
| `cache_ttr` | `true` | Keep TTR fits in a process-wide cache, reused by later evaluations against the same real table |

`n_trials` (the old hyperparameter search) is accepted and ignored.

## Privacy

Privacy scores are 1 for "no more disclosure than an independent sample" and 0 for "as bad as a copy". All dataset-based metrics compare the training rows (members) with the **holdout** (non-members). **Without a holdout these eight metrics are `not_applicable`.**

### `privacy.dataset_based.attacks`

Each attack is audited in the tail. ε̂ is the lower 95 % confidence bound of `max_t log(TPR(t) / FPR(t))`, with thresholds set on the holdout, and the score is `e^(−ε̂)`. A few memorized records lower the score even when the average-case AUC barely moves.

| Id | Attack | Parameters |
|---|---|---|
| `privacy.mia` | Membership inference: how much closer a record is to the synthetic table than to the other real records | `max_records` (5000), `min_records` (10) |
| `privacy.inference_attack` | Attribute inference: guess a sensitive value from the closest synthetic record on the other columns | `sensitive_columns` (default: the target), `n_bins` (5) |
| `privacy.record_linkage` | Linkage on the quasi-identifiers: does a synthetic record match a training record unusually well? | `linking_columns` (default: all but the target), `reference_quantile` (0.5), `distance_threshold` |

### `privacy.dataset_based.syntactic`

k-anonymity, l-diversity and t-closeness evaluated **as attacks on the released synthetic table**, relative to the holdout. The score is `1 − max(0, (rate − baseline) / (1 − baseline))`. Numeric quasi-identifiers are generalized into `n_bins` quantile bins. The target is never a quasi-identifier.

| Id | Attack succeeds when the victim's synthetic class… | Parameters |
|---|---|---|
| `privacy.k_anonymity` | has fewer than `target_k` records | `quasi_identifiers`, `target_k` (5), `n_bins` (5) |
| `privacy.l_diversity` | has fewer than `target_l` sensitive values and its mode is the victim's value | `quasi_identifiers`, `sensitive_columns` (default: the target), `target_l` (3), `n_bins` (5) |
| `privacy.t_closeness` | is farther than `threshold_t` (EMD) from the global sensitive distribution, towards the victim's value | `quasi_identifiers`, `sensitive_column(s)` (default: the target), `threshold_t` (0.2), `n_bins` (5) |

### `privacy.dataset_based.empirical_similarity`

Average-case views of closeness:

| Id | Score | Parameters |
|---|---|---|
| `privacy.dcr` | For each synthetic record, is its closest real record a training or a holdout record? Risk = share above the share expected without memorization. Score = `1 − risk`. | `columns` |
| `privacy.nnaa` | Nearest-neighbour adversarial accuracy against the holdout minus that against the training rows. Score = `1 − clip(loss / 0.5, 0, 1)`. | `exclude_self` (`true`) |

Distances use a shared mixed-type encoding:

- numeric columns are z-scored on the real data, with missingness indicators;
- categoricals are one-hot encoded and weighted so that a mismatch costs 1;
- ordinals use Gower's rank distance.

### `privacy.mechanism_based`

| Id | Score | Parameters |
|---|---|---|
| `privacy.differential_privacy` | `exp(−ε/2)` of the declared budget, which is trusted and not verified. 0 when δ ≥ 1/n. NaN with an error when no ε is configured and the generator reports none. | `epsilon`, `delta`, `verify_empirically` |

## Not in the taxonomy

`utility.classification_efficiency` and `utility.regression_efficiency` are also registered. They are `utility.ml_efficiency` with the task forced, and they belong to no category.
