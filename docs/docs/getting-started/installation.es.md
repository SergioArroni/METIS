# Instalación

METIS 2.0 está publicado en PyPI como **`metis-val`**. El nombre de importación y el comando son `metis`.

## Requisitos

- Python **3.14** o posterior (`requires-python = ">=3.14"`).
- Las dependencias básicas se instalan con el paquete: numpy, pandas (por debajo de 3, porque `sdv` y `smartnoise-synth` aún lo limitan), scipy, scikit-learn, PyYAML y CatBoost. CatBoost es el modelo que usan la utilidad y el discriminador. Los generadores del benchmark necesitan además SDV 2, pgmpy, smartnoise-synth y torch.

## Desde PyPI

```bash
pip install metis-val
```

### Extras

| Extra | Instala | Uso |
|---|---|---|
| `ml` | catboost, xgboost, lightgbm | Bibliotecas adicionales de gradient boosting |
| `dev` | pytest, pytest-cov, ruff, pre-commit, mypy | Desarrollo y tests |
| `docs` | mkdocs-material, mkdocs-minify-plugin | Construir este sitio |
| `all` | `dev` + `ml` | Todo salvo `docs` |

```bash
pip install "metis-val[all]"
```

## Desde el código fuente

```bash
git clone https://github.com/SergioArroni/METIS.git
cd METIS
pip install -e ".[dev]"
```

## Comprobar la instalación

```bash
metis version
metis --help
```

`python -m metis` ejecuta la misma interfaz de línea de comandos.

!!! note "Construir la documentación"
    ```bash
    pip install "metis-val[docs]"
    mkdocs serve -f docs/mkdocs.yml
    ```
