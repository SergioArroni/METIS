# Aggregation

After calibration, METIS combines the metric values level by level along the [taxonomy](taxonomy.md). Each level aggregates the **scores of the level below**, never the raw metric values. A category therefore weighs the same whatever its number of metrics.

| Level | From → to | Operator |
|---|---|---|
| L1 | metrics → subcategory | mean |
| L2 | subcategories → category | mean |
| L3 | categories → dimension | `ssd` |
| L4 | dimensions → composite | `ssd` |

The operators are **fixed** in METIS 2.0 (`metis/application/aggregator.py`):

- **Mean at L1 and L2.** A subcategory holds metrics that measure the same thing. A median of a few of them would ignore a defect that only some of them see.
- **SSD at L3 and L4.** Dimensions and categories measure different things. A failure in one of them must not be averaged away.

Metrics listed directly under a category (`utility.log_loss`, `privacy.differential_privacy`) form one group of their own at L1.

## The `ssd` operator

`ssd` is the certainty equivalent of an exponential utility, with constant absolute risk aversion λ. It is consistent with second-order stochastic dominance:

```text
ssd(x₁…xₙ) = −(1/λ) · ln( mean( e^(−λ·xᵢ) ) )
```

The result lies between the minimum and the mean of its inputs. At λ → 0 it is the mean. As λ grows it moves towards the worst value. METIS uses **λ = 3** (`DEFAULT_RISK_AVERSION` in `metis/infrastructure/metrics/aggregation/stochastic_dominance.py`). This value keeps a total failure of one dimension below a table that is mediocre in all three, and it never lets the composite collapse onto the worst dimension alone.

```yaml
aggregation:
  risk_aversion: 3        # λ, must be a positive number
```

## Weights

`aggregation.weights` gives a weight to any node of the taxonomy. A weight is **relative to the node's siblings only** (the default is 1):

```yaml
aggregation:
  weights:
    utility: 2                         # a dimension, in the composite
    fidelity.conditional: 2            # a category, within fidelity
    fidelity.marginal.tails: 3         # a subcategory, within marginal
    fidelity.ks: 0                     # a metric, within its subcategory (0 = excluded)
```

| Key | Node |
|---|---|
| `fidelity`, `utility`, `privacy` | Dimension |
| `fidelity.marginal` | Category |
| `fidelity.marginal.tails` | Subcategory |
| `fidelity.ks` or `fidelity.marginal.tails.ks` | Metric |

- A weight of 0 excludes the node. A node whose children are all excluded has no score.
- With unequal weights, the mean becomes a weighted mean, and `ssd` uses weights normalized to sum 1 inside the expectation.
- Unknown keys, a node named twice (for example `fidelity.ks` and `fidelity.marginal.tails.ks`), and negative or non-numeric values raise a `ValueError` that lists the valid keys.
- `utility.ml_efficiency` is the **category** here. The metric of the same name is `utility.ml_efficiency.aggregate.ml_efficiency`.
- A metric directly under a category is named by its id (`utility.log_loss`) or by `<dimension>.<category>.<name>` (`utility.probabilistic.log_loss`).

## What enters, what does not

- Metrics with status `not_applicable` do not enter. Examples: no column of their type, no holdout for privacy, no target for utility, excluded by calibration. They are listed in `<dimension>_not_applicable`.
- Metrics that **failed** (`error`, non-finite value) do not enter either. They are listed in `<dimension>_failed_metrics`, and `<dimension>_complete` is set to `false`, so a score built from fewer metrics is flagged.
- A dimension without a finite score is left out of the composite. `composite_families` lists the dimensions that entered.
- Domain rules never enter a score. See [Domain rules](domain-rules.md).

## Output

`summary.aggregates` (and `scores` in `summary.json`) holds:

| Key | Content |
|---|---|
| `composite_score` | L4 |
| `fidelity_score`, `utility_score`, `privacy_score` | L3 |
| `<dimension>_score_raw` | L3 before calibration (only when calibrated) |
| `hierarchy` | Every category and subcategory score, with counts, metric lists, applied weights and failed metrics (`hierarchy_breakdown` in `summary.json`) |
| `calibrated_metrics`, `calibration_excluded`, `calibration_missing`, `calibration_errors`, `calibration_warnings` | See [Calibration](calibration.md) |
| `composite_score_calibrated` | `false` if the calibration of some metric raised an error |
| `composite_weights` | Dimension weights, when given |

!!! note "Legacy aggregator files"
    `calibration.aggregators_file` still loads an aggregator file tuned by METIS 1.x, which overrides the operators above. METIS 2.0 no longer produces these files, and `calibration.tune_aggregators` is ignored.
