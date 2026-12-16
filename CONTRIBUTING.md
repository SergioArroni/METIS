# Contributing to METIS

Thanks for your interest in METIS. Bug reports, questions and pull requests are welcome.

## Reporting a bug

Open an issue with the bug template. Include the METIS version (`metis version`), the Python
version, a minimal config and the smallest table that reproduces the problem. Do not attach
private or personal data.

## Development setup

METIS needs Python 3.14 or later.

```bash
git clone https://github.com/SergioArroni/METIS.git
cd METIS
pip install -e ".[dev,benchmark]"
pre-commit install
```

## Before opening a pull request

```bash
ruff check metis tests
ruff format metis tests
pytest tests/unit
```

- Open the pull request against `main`. Direct pushes to `main` are disabled, and CI (lint,
  unit tests and the package build) must pass before merging.
- Keep each pull request to one topic, and add a test for every bug fix or new behaviour.
- A change that moves the scores of existing metrics must say so in the description, with
  the before and after values on at least one table.
- Write code, comments and documentation in English. The documentation site also has
  Spanish and Chinese pages: update them when you change the English one, or say in the pull
  request that they need updating.

## Releases

The version lives in `version.py`. A release is a GitHub release whose tag is `v` plus that
version; publishing it uploads the package to PyPI.
