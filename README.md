# METIS

[![PyPI](https://img.shields.io/pypi/v/metis-val.svg)](https://pypi.org/project/metis-val/)
[![CI](https://github.com/SergioArroni/METIS/actions/workflows/ci.yml/badge.svg)](https://github.com/SergioArroni/METIS/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue.svg)](https://sergioarroni.github.io/METIS/docs/)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/SergioArroni/METIS/blob/main/LICENSE)

**Calibrated evaluation of synthetic tabular data across fidelity, utility and privacy.**

METIS compares a synthetic table with the real table it was generated from and gives scores
that can be read together. The metrics are organised in a hierarchy (dimension, category,
subcategory, metric). Each metric is harmonised according to its type and calibrated between
two references measured on the real table itself. The scores are then aggregated level by
level, up to one score per dimension and a composite.

| Dimension | Question it answers | Examples |
|---|---|---|
| **Fidelity** | Do the synthetic rows reproduce the statistics of the real ones? | KS, Wasserstein, MMD, Cramér's V, a discriminator |
| **Utility** | Does a model trained on synthetic data work on real data? | TSTR on an absolute scale, log-loss |
| **Privacy** | How much do the synthetic rows reveal about the training rows? | DCR, NNAA, membership inference, record linkage |

**Documentation:** https://sergioarroni.github.io/METIS/docs/ (English, Spanish and Chinese).

## Installation

METIS needs Python 3.14 or later.

```bash
pip install metis-val
```

The generators of the benchmark module (`metis.sota_models`: CTGAN, TVAE, Gaussian copula,
Bayesian network, DP-CTGAN and baselines) need extra dependencies:

```bash
pip install "metis-val[benchmark]"
```

## Quickstart

You need three tables with the same columns: the real rows the generator was trained on, the
synthetic rows, and a holdout of real rows the generator never saw.

```bash
metis infer-schema data/real/train.csv > schema.yaml   # draft the column types, then review them
metis calibrate --config config.yaml                    # measure the references once (cached)
metis evaluate  --config config.yaml                    # score the synthetic table
```

The same from Python:

```python
from metis import Evaluator

summary = Evaluator().run_from_config("config.yaml")

# or with DataFrames already in memory
summary = Evaluator().evaluate(real, synthetic, config, seed=42)
```

The report gives the composite score, the score of each dimension and every node of the
hierarchy down to each metric, in JSON and Markdown. The
[quickstart](https://sergioarroni.github.io/METIS/docs/getting-started/quickstart/) walks
through a complete config, and `metis/configs/` holds example configs for public datasets.

## What is in the box

- **Metrics:** fidelity (marginal, conditional and global), utility and privacy (attacks
  against the training rows, with a holdout as control), plus a separate axis that checks
  declared domain rules. The [metric reference](https://sergioarroni.github.io/METIS/docs/reference/metrics/)
  lists every metric with its definition.
- **Column types:** nominal, ordinal, continuous and discrete columns, declared in a schema
  or inferred with `metis infer-schema`. Each metric receives the view of the table its type
  needs.
- **Calibration:** per-metric references measured on the real table, cached by a fingerprint
  of the data and the config.
- **Benchmark:** `metis.sota_models` trains several generators over several seeds and ranks
  them with Friedman and Nemenyi tests. See the
  [benchmark guide](https://sergioarroni.github.io/METIS/docs/guides/benchmark/).

## Contributing

To add a metric or a generator, see the
[extending guide](https://sergioarroni.github.io/METIS/docs/guides/extending/). Bug reports and
pull requests are welcome; see [CONTRIBUTING.md](https://github.com/SergioArroni/METIS/blob/main/CONTRIBUTING.md).
For security issues, follow [SECURITY.md](https://github.com/SergioArroni/METIS/blob/main/SECURITY.md).

## Citation

If you use METIS in your work, please cite it. GitHub's "Cite this repository" button uses
[CITATION.cff](https://github.com/SergioArroni/METIS/blob/main/CITATION.cff).

```bibtex
@software{metis2026,
  author = {Arroni, Sergio},
  title  = {{METIS}: calibrated evaluation of synthetic tabular data},
  year   = {2026},
  url    = {https://github.com/SergioArroni/METIS}
}
```

## License

[MIT](https://github.com/SergioArroni/METIS/blob/main/LICENSE)
