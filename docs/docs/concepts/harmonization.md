# Harmonization

Metrics speak different languages. KS is a distance in [0, 1], Wasserstein is in the units of the column, Cramér's V is an association, and an attack produces an ε. **Harmonization** maps every metric to one scale before anything else happens:

> **[0, 1], where 1 is the best value.**

A harmonized value is still an *absolute* reading. On its own it does not say whether 0.8 is good for this table. That is the job of [calibration](calibration.md), which rescales each fidelity and privacy metric between two anchors measured on the real table.

```text
raw value ──► harmonized value [0, 1] ──► calibrated value [0, 1] ──► aggregation
            (this page)                  (fidelity, privacy)
```

## Fidelity

Fidelity metrics are computed **per column** (marginal), **per pair** (conditional) or **on the whole table** (global).

1. **Scale-free raw value.** Metrics measured in the units of the column are made scale-free first. Wasserstein is divided by the real column's standard deviation, and the KDE integrated squared error is multiplied by it. Scale deltas are relative to a real spread: `delta_mean` uses the real standard deviation, `delta_median` the real IQR.
2. **Harmonization.** The function of the metric's type is applied (table below).
3. **Mean.** The metric value is the mean over the valid columns or pairs. A metric with no applicable column is `not_applicable`. One whose columns all failed is an error (NaN with `details["error"]`). Neither is ever a silent 0.

Conditional metrics compare an association measured on both tables. Each pair contributes the delta `|real − synthetic|`, which is then harmonized as a distance.

| Type | Formula | Used by |
|---|---|---|
| Bounded distance | `1 − x` | `ks`, `anderson_darling`, `hellinger`, `delta_exceedance`, `tvd`, `js`, `gini_delta`, `energy_distance`, and the pair deltas of `pearson`, `spearman`, `dcor`, `eta_squared`, `point_biserial`, `kruskal_epsilon`, `cramers_v`, `theils_u`, `chi2_stat` |
| Unbounded distance | `exp(−x / scale)` | `wasserstein` (scale 0.5), `kde_ise` (0.1), `mmd` (0.1), `kl` (1.0), `psi` (0.25), `mi` pair delta (1.0) |
| Delta | `1 / (1 + abs(x))` | `delta_mean`, `delta_median`, `delta_iqr`, `delta_mad`, `cohens_d`, `entropy_delta` |
| Similarity | `clip(x, 0, 1)` | `discriminator` (`2·(1 − AUC)`), `correlation_matrix`, `outliers_coverage` |

The map is `METRIC_NORMALIZATION_MAP` in `metis/shared/normalization.py`. Several metrics are built so that their raw value already lives in [0, 1]:

- `energy_distance` uses the energy coefficient `H = E(P,Q) / (2·E‖X−Y‖)`, which does not grow with the number of columns.
- `anderson_darling` uses the bias-corrected discrepancy divided by its maximum.
- `chi2_stat` uses the bias-corrected squared Cramér's V.
- `discriminator` uses `2·(1 − AUC)` of a CatBoost classifier separating real from synthetic rows in 3-fold cross-validation.

## Privacy

Each privacy metric computes its score in [0, 1] itself (1 = most private), **relative to a control**. The control is real rows the generator never saw, i.e. the holdout:

| Metric | Score |
|---|---|
| `mia`, `inference_attack`, `record_linkage` | `e^(−ε̂)`. ε̂ is a lower confidence bound on `log(TPR/FPR)` of the attack, audited at low false-positive rates with the holdout as non-members. |
| `k_anonymity`, `l_diversity`, `t_closeness` | `1 − excess risk`. This is the attack success rate on training rows above its rate on holdout rows. |
| `dcr` | `1 − risk`. The risk is the share of synthetic rows whose closest real row is a training row, above the share expected without memorization. |
| `nnaa` | `1 − clip(loss / 0.5, 0, 1)`. The loss is the nearest-neighbour adversarial accuracy against the holdout minus that against the training rows. |
| `differential_privacy` | `exp(−ε/2)` of the declared ε. It is 0 when δ ≥ 1/n. |

See [Metrics](../reference/metrics.md#privacy) for each definition.

## Utility

Utility is harmonized on an **absolute scale** and is not calibrated. 0 is a model that ignores the features, and 1 is a model trained on another real sample of the same size. With `m` the macro one-vs-rest ROC AUC (classification), the MAE (regression) or the quadratic weighted kappa (ordinal target), and `m0` the best model without features:

```text
gain(x)   = x − m0          (classification)      m0 − x   (regression)
utility_s = clip((g_TTR − l − |gain(m_s) − g_TTR|) / (u − l), 0, 1)
l = z·σ     u = g_TTR − z·√2·σ     z = 1.645
```

Here σ is the sampling noise of the TTR gain, estimated by refitting TTR on half-samples of the real training rows. The scale is **symmetric**: landing above the real baseline costs as much as landing below it. Within `z·√2·σ` of TTR the score is 1. If the real table carries no signal measurable at its size (TTR gain ≤ 3·√2·σ), utility is `not_applicable`. See [Metrics](../reference/metrics.md#utility).

## Raw values in the reports

`all_metrics.json` keeps, per metric, the per-column or per-pair raw values and harmonized values in `details`. The run's `<dimension>_score_raw` aggregates are the dimension scores before calibration.
