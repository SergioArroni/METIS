# 安装

METIS 在 PyPI 上以 **`metis-val`** 发布。导入名和命令名都是 `metis`。

## 环境要求

- Python **3.14** 或更高版本（`requires-python = ">=3.14"`）。
- 核心依赖会随包一起安装：numpy、pandas（低于 3，因为 `sdv` 和 `smartnoise-synth` 仍限制其版本上限）、scipy、scikit-learn、PyYAML 和 CatBoost。CatBoost 是效用指标和判别器背后的模型。基准测试中的生成器还需要 SDV 2、pgmpy、smartnoise-synth 和 torch。

## 从 PyPI 安装

```bash
pip install metis-val
```

### 可选依赖（extras）

| Extra | 安装内容 | 用途 |
|---|---|---|
| `ml` | catboost, xgboost, lightgbm | 额外的梯度提升库 |
| `dev` | pytest, pytest-cov, ruff, pre-commit, mypy | 开发与测试 |
| `docs` | mkdocs-material, mkdocs-minify-plugin | 构建本站点 |
| `all` | `dev` + `ml` | 除 `docs` 外的全部内容 |

```bash
pip install "metis-val[all]"
```

## 从源码安装

```bash
git clone https://github.com/SergioArroni/METIS.git
cd METIS
pip install -e ".[dev]"
```

## 检查安装

```bash
metis version
metis --help
```

`python -m metis` 运行的是同一个命令行界面。

!!! note "构建文档"
    ```bash
    pip install "metis-val[docs]"
    mkdocs serve -f docs/mkdocs.yml
    ```
