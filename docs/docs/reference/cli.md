# CLI

The `metis` command is installed with the package (`metis = "metis.interface.cli:main"`). `python -m metis` is equivalent.

```text
metis {evaluate,calibrate,infer-schema,version} ...
```

Without a subcommand, it prints the help. Every subcommand sets up logging to the console.

## `metis evaluate`

Runs the full pipeline from a YAML config.

```bash
metis evaluate --config config.yaml
metis evaluate -c config.yaml
```

| Option | Required | Description |
|---|---|---|
| `--config`, `-c` | yes | Path to the YAML config |

It calibrates (or loads cached bounds) when the config has a `calibration` section. It writes the reports of `report.formats` into `report.output_dir`. It prints:

```text
Evaluation complete — composite score: <composite>
Warning: <metric id> is <z> sd below another real sample      # one line per calibration warning
```

Exit code 0 on success. On failure it prints `Error: <message>` to stderr and exits with 1.

## `metis calibrate`

Measures and caches the per-metric calibration bounds of the real table.

```bash
metis calibrate --config config.yaml
metis calibrate -c config.yaml -n 20
```

| Option | Required | Description |
|---|---|---|
| `--config`, `-c` | yes | Path to the YAML config |
| `--iterations`, `-n` | no | Overrides `calibration.n_iterations` |

It uses the same defaults, seed and cache as the calibration step of `evaluate`, so a later `evaluate` with the same config finds the bounds. It prints `Calibration complete:` followed by the bounds summary. `data.synthetic` must be present in the config but may be `"None"`. `python -m metis.calibrate --config …` is an alias.

## `metis infer-schema`

Proposes a schema for a real CSV.

```bash
metis infer-schema data/real/train.csv
metis infer-schema data/real/train.csv --sep ";" > schema.yaml
```

| Argument | Required | Description |
|---|---|---|
| `csv` | yes | Path to the real table (CSV) |
| `--sep` | no | CSV separator. By default it is sniffed. |

It prints a `schema:` block, one line per column, preceded by that column's notes as YAML comments:

```yaml
schema:
  # <column>: <why it was typed so, and any doubt>
  <column>: {type: discrete, step: 1.0}
```

Review the result before using it. Ordinals are never inferred. See [Types and schema](../concepts/types-and-schema.md#inferring-a-schema).

## `metis version`

```bash
metis version
```

Prints `METIS` followed by the version string of the installed `metis` package.

## Benchmark

The benchmark has no subcommand. Run it from Python with `BenchmarkOrchestrator` (see [Benchmark](../guides/benchmark.md)).
