# Changelog

All notable changes to METIS are documented here.

## [2.0.0] — 2026-12-14

METIS 2.0 changes how columns are typed, how metrics are calibrated and how scores are aggregated. Configs and calibration files of 1.x need updating. See [Migrating](#migrating-from-1x) below.

### Packaging

- Requires **Python ≥ 3.14**.
- Published on PyPI as **`metis-val`**, with extras `ml`, `dev`, `docs` and `all`.
- Benchmark generators run on SDV 2, pgmpy, smartnoise-synth and torch. pandas stays below 3 because of SDV and smartnoise.

### Types and schema

- **Five column types**: `nominal`, `ordinal` (with required `levels`), `continuous` (optional `datetime: true`, in seconds), `discrete` (`levels` or `step`) and `id`.
- The 1.x types `categorical`, `boolean`, `text`, `code_numeric`, `datetime` and `geospatial`, and the key `ranges`, now **raise an error** that names the replacement.
- Ordinals are read in two views, the level for frequencies and the rank for distances and order, and each pair of variables is counted once per metric.
- Missing values are kept instead of dropping incomplete rows. Unreadable synthetic values are treated as missing and counted.
- New **`metis infer-schema <csv> [--sep]`** proposes a schema with its reasons as comments. `data.schema: auto` infers it at run time.

### Taxonomy

- 47 metrics in the taxonomy (fidelity 32, utility 6, privacy 9). Categories are split into subcategories of metrics that measure the same thing; `utility.probabilistic` and `privacy.mechanism_based` hold a single metric directly.
- Fidelity: `global` (`distances`, `detection`), `marginal` (`tails`, `scales`, `coverage`), `conditional` (`num_num`, `num_cat`, `cat_cat`). `correlation_matrix` moved to `num_num` and `outliers_coverage` to `tails`.
- New `fidelity.discriminator`: a classifier two-sample test (CatBoost, ROC AUC).
- Utility: `ml_efficiency` (`standalone`, `aggregate`) and `probabilistic`. New `utility.log_loss` scores TSTR by log-loss.
- Privacy: the three attacks (`mia`, `inference_attack`, `record_linkage`) form one subcategory, `attacks`. `syntactic` and `empirical_similarity` are the other dataset-based subcategories.

### Metrics

- Privacy attacks are audited in the tail: an ε lower bound against the holdout, with score `e^(−ε̂)`. k-anonymity, l-diversity and t-closeness are evaluated as attacks relative to the holdout. DCR and NNAA compare training rows with holdout rows. **Without a holdout, the dataset-based privacy metrics do not apply.** The SDK emits a `MissingHoldoutWarning`.
- `privacy.differential_privacy` no longer assumes a default ε.
- Utility uses an absolute, symmetric scale between a model without features (0) and another real sample (1). The model is CatBoost with its defaults and early stopping, with no hyperparameter search. The classification metric is the macro ROC AUC. Utility is `not_applicable` when the target carries no measurable signal.
- Every metric result has a `status`: `ok`, `not_applicable` or `error`. Metrics that did not apply or failed never enter a score as 0.

### Calibration

- Calibration is **per metric**, never per dimension. Each fidelity and privacy metric gets its own anchors from `n` iterations that split the real table into train / holdout / unseen (60/20/20, stratified by the target):
    - fidelity: upper reference the unseen part, lower reference uniform noise;
    - privacy: upper reference the unseen part, lower reference an exact copy of the train part;
    - both are measured with the holdout.
- Anchors sit at the one-sided 95 % quantile of each reference. A metric whose range is below 5 × its noise is excluded with its reason.
- Utility is not calibrated. The calibration decides once per table whether the target has signal, and stores that decision with the bounds.
- New **per-metric warning** (`calibration_warnings`): a metric more than 5 standard deviations below another real sample is listed without changing the score. `metis evaluate` prints it.
- A warning is given when the evaluated tables are larger than the calibration parts.
- Bounds file format 3. Format-2 files are rebuilt on load, and family-level files from 1.x are rejected.

### Aggregation

- **Fixed operators**: the mean from metrics to subcategory and from subcategories to category, and `ssd` (exponential certainty equivalent, λ = 3) from categories to dimension and from dimensions to composite. `calibration.tune_aggregators` is ignored.
- Default risk aversion λ = 3 (`aggregation.risk_aversion`).
- `aggregation.weights` accepts any node of the taxonomy, relative to its siblings.
- Each dimension lists its `not_applicable` and failed metrics and flags itself incomplete.

### Domain rules

- New transversal axis, `data.constraints`. Rules come from the schema (levels, lattice) and from user rules: `range`, `allowed`, `grid`, `compare`, `linear`, `derived`, `present`, `absent` and `conditional`. Each is reported as a violation share with a 95 % Wilson interval, and checked on the real table too. These rules never enter a score.

### Benchmark

- Twelve registered generators (plus the alias `bayesian_network` for `bn`). The split is the same as the calibration's. Every generator produces as many rows as the unseen part, and `real_data` returns the unseen rows.
- `adsgan` is no longer registered: it used to train CTGAN under that name.

### Migrating from 1.x

| 1.x | METIS 2.0 |
|---|---|
| `categorical`, `boolean`, `text`, `code_numeric` | `nominal` |
| `datetime` | `continuous` with `datetime: true` |
| `geospatial` | `continuous` |
| `discrete` with `ranges` | `discrete` with `levels` or `step` |
| Family-level calibration files | Recalibrate (`metis calibrate`) |
| `calibration.tune_aggregators` | Remove it (ignored) |
| Privacy without a holdout | Add `data.holdout` / `holdout=` |

## [0.1.0] — 2026-05-26

### Added

- Initial public release
- 48 metrics across Fidelity (26), Utility (5), and Privacy (9)
- Empirical bound calibration with caching
- Stochastic dominance aggregation
- Benchmark mode with Friedman-Nemenyi statistical testing
- 13 generators (7 baselines + 6 SOTA)
- CLI with `evaluate`, `calibrate`, and `version` commands
- Python SDK with `Evaluator` class and `evaluate_from_config()`
- YAML-driven configuration
- JSON and Markdown report generation
- Multi-run evaluation with cross-run statistics
- SonarCloud integration for code quality
- MkDocs documentation site
- PyPI publication as `metis-val`
