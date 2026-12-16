# Benchmark generators

The benchmark trains several generators on the same real table, evaluates each one with METIS over several seeds, and ranks them with a statistical test. It lives in `metis.sota_models`. There is no CLI subcommand: run it from Python.

The generators need the `benchmark` extra:

```bash
pip install "metis-val[benchmark]"
```

## How a benchmark run works

For every seed (`reproducibility.seed`, `+1`, …, `n_runs` seeds):

1. **Split.** The real table (schema columns only, `id` columns stripped) is split into **train / holdout / unseen**. The default fractions are 60/20/20, stratified by the target for classification. All generators of a seed get the same split.
2. **Train.** Each generator is fitted on the train part, with the declared types: nominal, ordinal with its levels, continuous and discrete. Dates are trained as seconds and turned back into dates afterwards.
3. **Generate.** Each generator produces `len(unseen) × sample_ratio` rows. `real_data` returns the unseen rows themselves.
4. **Evaluate.** Each synthetic table is evaluated against the train part, with the holdout. This is the same pipeline as `metis evaluate`.

If the config has a `calibration` section, the bounds are computed (or loaded from the cache) **once on the whole real table** before the loop, and every evaluation uses them. The calibration's own splits never reuse a benchmark seed.

## Configuration

The benchmark reads the same YAML as the evaluation, plus a `benchmark` section (based on `metis/configs/config_cardio.yaml`):

```yaml
data:
  real: "data/real/cardio_train.csv"
  synthetic: "None"
  target: "cardio"
  task_type: "classification"
  schema: { ... }

metrics: [ ... ]

reproducibility:
  seed: 42

calibration:
  n_iterations: 10

benchmark:
  enabled: true
  output_dir: "metis/sota_models/results/benchmark_cardio"   # required
  n_runs: 5                     # seeds 42..46 (default 3)
  sample_ratio: 1.0             # synthetic rows per unseen row (default 1.0)
  persist_artifacts: true       # keep synthetic CSVs (default true)
  # split: [0.6, 0.2, 0.2]      # train / holdout / unseen
  generators:                   # required
    - name: "real_data"
      params: {}
    - name: "uniform_noise"
      params: {}
    - name: "bootstrap"
      params: {}
    - name: "smotenc"
      params: {k_neighbors: 5}
    - name: "delete_zero"
      params: {deletion_rate: 0.5}
    - name: "delete_mean"
      params: {deletion_rate: 0.5}
    - name: "gaussian_copula"
      params: {}
    - name: "bn"
      params: {max_parents: 3}
    - name: "cart"
      params: {max_depth: 10, min_samples_split: 10}
    - name: "ctgan"
      params: {epochs: 300, batch_size: 500}
    - name: "tvae"
      params: {epochs: 300, batch_size: 500}
    - name: "dpctgan"
      params: {epsilon: 1.0, epochs: 300, batch_size: 500, sigma: 1.0}
  statistical_test:
    method: "friedman-nemenyi"
    alpha: 0.05
```

## Run it

```python
from metis.sota_models import BenchmarkOrchestrator, BenchmarkReporter

orch = BenchmarkOrchestrator("metis/configs/config_cardio.yaml")
results = orch.run_benchmark()            # writes <output_dir>/benchmark_results.json

scores = orch.get_aggregated_scores()     # one row per generator: mean and std per dimension

BenchmarkReporter(results, "metis/sota_models/results/benchmark_cardio").generate_reports(
    statistical_test="friedman-nemenyi", alpha=0.05
)
```

!!! note
    `run_benchmark` does not write the comparison reports by itself. Call `BenchmarkReporter.generate_reports` with the test and α you want. The `benchmark.statistical_test` section is read into the benchmark settings, but the reporter takes its method and α as arguments.

`benchmark.enabled: false` makes `run_benchmark` raise, so the same file can keep a benchmark section without running it.

## Generators

`GeneratorRegistry.available()` lists the registered keys (`metis/sota_models/generators/registry.py`). There are 12 generators, plus one alias:

| Key | Kind | Parameters (defaults) |
|---|---|---|
| `real_data` | Reference: rows of the unseen real part | none |
| `uniform_noise` | Baseline: uniform noise over each column | none |
| `bootstrap` | Baseline: random sampling of training rows | none |
| `smotenc` | Baseline: SMOTE-NC interpolation | `k_neighbors` (5). `target_column` and `task_type` are filled in from `data`. |
| `delete_zero` | Baseline: delete values and impute zero | `deletion_rate` (0.1) |
| `delete_mean` | Baseline: delete values and impute the mean | `deletion_rate` (0.1) |
| `gaussian_copula` | Baseline: Gaussian copula (SDV) | none |
| `bn` (alias `bayesian_network`) | Bayesian network (pgmpy) | `max_parents` (3) |
| `cart` | Sequential CART synthesizer, as in synthpop | `max_depth` (None), `min_samples_split` (10), `min_samples_leaf` (5) |
| `ctgan` | CTGAN (SDV) | `epochs` (300), `batch_size` (500) |
| `tvae` | TVAE (SDV) | `epochs` (300), `batch_size` (500) |
| `dpctgan` | DP-CTGAN (smartnoise-synth) | `epsilon` (1.0), `epochs` (300), `batch_size` (500), `sigma` (1.0) |

Every generator also receives `random_state` = the seed.

!!! warning "ADS-GAN"
    `ADSGANGenerator` is exported but **not registered**, and constructing it raises `NotImplementedError`. It used to train CTGAN under that name. Use `ctgan` explicitly, or register a real implementation.

## Outputs

| File | Written by | Content |
|---|---|---|
| `benchmark_results.json` | `run_benchmark` | Every generator × seed: aggregates, metric values and the synthetic CSV path |
| `synthetic_artifacts/<timestamp>/<dataset>/<generator>_seed<seed>.csv` | `run_benchmark` | Synthetic tables when `persist_artifacts: true`. Otherwise they go to a temporary directory that is removed at the end. Real parts are never written. |
| `benchmark_comparison.md` | `BenchmarkReporter` | Summary, rankings and tests |
| `benchmark_comparison.json` | `BenchmarkReporter` | The same, machine-readable |
| `scores_raw.csv` | `BenchmarkReporter` | Score per generator and seed |
| `summary_statistics.csv` | `BenchmarkReporter` | Mean and spread per generator |
| `rankings_<dimension>.csv` | `BenchmarkReporter` | Average rank per generator |

`metis.sota_models.comparison.reporter.compare_across_datasets` combines several benchmark outputs into `cross_dataset_comparison.json` and `cross_dataset_comparison.md`.

## Statistical tests

`get_statistical_test(name, alpha)` accepts:

- `friedman-nemenyi` (also `friedman`, `nemenyi`): a Friedman test over the generators, blocked by seed, followed by Nemenyi post-hoc comparisons;
- `wilcoxon`: Wilcoxon signed-rank test, for comparing exactly two generators.

## Adding a generator

See [Extending METIS](extending.md#add-a-generator).
