# METIS 2.0

METIS evaluates **synthetic tabular data** against the real table it imitates. It measures three dimensions, **fidelity**, **utility** and **privacy**. It also reports whether the synthetic rows respect the **domain rules** you declare.

```bash
pip install metis-val
metis infer-schema data/real/train.csv      # draft the column types
metis calibrate --config config.yaml        # anchors for this real table
metis evaluate  --config config.yaml        # scores and reports
```

## What a run gives you

| Output | Where | Meaning |
|---|---|---|
| `composite_score` | `summary.json`, `summary.md` | Fidelity, utility and privacy combined with a risk-averse operator |
| `fidelity_score`, `utility_score`, `privacy_score` | same | One score per dimension, in [0, 1], 1 = best |
| `hierarchy` | `summary.json` (`hierarchy_breakdown`) | Score of every category and subcategory |
| Per-metric values | `all_metrics.json` | Harmonized value of every metric, with its details (raw values per column or pair, reasons) |
| `calibrated_metrics` | `summary.json` | Value of every calibrated metric after calibration |
| `calibration_warnings` | `summary.json`, CLI output | Metrics far below what another real sample scores |
| `constraints` | `summary.json` | Share of synthetic rows that break each domain rule, with a 95 % interval |

## How METIS 2.0 scores

1. **Typing.** Every column is one of five types: `nominal`, `ordinal`, `continuous`, `discrete` or `id`. See [Types and schema](concepts/types-and-schema.md).
2. **Harmonization.** Each metric maps its raw value to [0, 1], with 1 as the best value. See [Harmonization](concepts/harmonization.md).
3. **Calibration.** Fidelity and privacy metrics are rescaled per metric between two empirical anchors measured on the real table. An unseen real sample scores 1. Noise or an exact copy scores 0. See [Calibration](concepts/calibration.md).
4. **Aggregation.** Metrics are combined into subcategories, categories, dimensions and a composite. The operators are fixed: the mean at the two lower levels and a second-order stochastic dominance certainty equivalent at the two upper levels. See [Aggregation](concepts/aggregation.md).
5. **Domain rules.** These are checked row by row and reported apart from the scores. See [Domain rules](concepts/domain-rules.md).

!!! info "Holdout"
    The dataset-based privacy metrics compare the generator's training rows with real rows it never saw. Give METIS that **holdout** (`data.holdout` in YAML, `holdout=` in Python). Without it, those eight metrics do not apply.

## The three dimensions

| Dimension | Categories |
|---|---|
| Fidelity | global, marginal, conditional |
| Utility | ml_efficiency, probabilistic |
| Privacy | dataset_based, mechanism_based |

The full list is in [Metrics](reference/metrics.md).

## Where to go next

- [Installation](getting-started/installation.md)
- [Quickstart](getting-started/quickstart.md): from a CSV to a report in five commands
- [Configuration](getting-started/configuration.md): a walk through a complete YAML
- [Changelog](changelog.md): what changed in METIS 2.0

The method is described in the METIS paper (in preparation). The source code is at [github.com/SergioArroni/METIS](https://github.com/SergioArroni/METIS) under the MIT license.
