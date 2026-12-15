# Installation

METIS is published on PyPI as **`metis-val`**. The import name and the command are both `metis`.

## Requirements

- Python **3.14** or newer (`requires-python = ">=3.14"`).
- The core dependencies are installed with the package: numpy, pandas (below 3, because `sdv` and `smartnoise-synth` still cap it), scipy, scikit-learn, PyYAML and CatBoost. CatBoost is the model behind utility and the discriminator. The benchmark generators also need SDV 2, pgmpy, smartnoise-synth and torch, installed with the `benchmark` extra.

## From PyPI

```bash
pip install metis-val
```

### Extras

| Extra | Installs | Use |
|---|---|---|
| `benchmark` | sdv, pgmpy, smartnoise-synth, torch | The generators of `metis.sota_models` |
| `dev` | pytest, pytest-cov, ruff, pre-commit, mypy | Development and tests |
| `docs` | mkdocs-material, mkdocs-minify-plugin, mkdocs-static-i18n | Building this site |
| `all` | `benchmark` + `dev` + `docs` | Everything |

```bash
pip install "metis-val[all]"
```

## From source

```bash
git clone https://github.com/SergioArroni/METIS.git
cd METIS
pip install -e ".[dev]"
```

## Check the installation

```bash
metis version
metis --help
```

`python -m metis` runs the same command-line interface.

!!! note "Building the docs"
    ```bash
    pip install "metis-val[docs]"
    mkdocs serve -f docs/mkdocs.yml
    ```
