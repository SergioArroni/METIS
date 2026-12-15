"""Regression tests for the pipeline, calibration and CLI fixes.

Each test pins one bug: the version reported, ``bounds_file`` with the
calibration disabled, ``data.schema: auto`` in the calibration, the YAML of
``metis infer-schema``, ``calibration.force`` with several runs, the
benchmark's calibration, the in-memory config in the calibration, the
column order in the data fingerprint and ``calibration.split`` in strict mode.
"""

from __future__ import annotations

import pytest

from metis.infrastructure.runtime.config import check_config_keys


def test_calibration_split_is_a_known_config_key():
    config = {
        "data": {"real": "r.csv", "synthetic": "s.csv", "schema": {"x": "continuous"}},
        "metrics": ["fidelity.ks"],
        "calibration": {"split": [0.6, 0.2, 0.2]},
    }
    assert check_config_keys(config, strict=True) == []


def test_data_fingerprint_tells_swapped_column_names_apart():
    import pandas as pd

    from metis.calibrate.cache.fingerprint import compute_data_fingerprint

    a = pd.DataFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    b = a.rename(columns={"x": "y", "y": "x"})  # same values, names swapped
    assert compute_data_fingerprint(a) != compute_data_fingerprint(b)
    assert compute_data_fingerprint(a) == compute_data_fingerprint(a.copy())


def _bounds_file(tmp_path):
    from metis.calibrate import CalibrationBounds

    bounds = CalibrationBounds()
    bounds.set_bounds("fidelity.ks", 0.1, 0.9)
    path = tmp_path / "bounds.json"
    bounds.save(str(path))
    return str(path)


def _ks_result(value=0.5):
    from metis.domain.entities import MetricResult

    return MetricResult(id="fidelity.ks", value=value, details={}, family="fidelity")


@pytest.mark.parametrize("off", [{"enabled": False}, {"mode": "default"}])
def test_disabled_calibration_does_not_load_bounds_file(tmp_path, monkeypatch, off):
    from metis.application import aggregator as aggregator_mod
    from metis.application.pipeline.aggregator import ResultAggregator
    from metis.domain.entities import EvalPlan

    seen = []
    real_init = aggregator_mod.Aggregator.__init__

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("calibration_bounds_path"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(aggregator_mod.Aggregator, "__init__", spy)
    plan = EvalPlan(metric_ids=["fidelity.ks"], seed=0)
    config = {"calibration": {"bounds_file": _bounds_file(tmp_path), **off}}
    ResultAggregator().aggregate([_ks_result()], plan, config)
    assert seen == [None]

    # Enabled, the file is still loaded.
    config["calibration"] = {"bounds_file": config["calibration"]["bounds_file"]}
    ResultAggregator().aggregate([_ks_result()], plan, config)
    assert seen[-1] == config["calibration"]["bounds_file"]


def test_infer_schema_yaml_parses_back_with_awkward_names_and_levels():
    import numpy as np
    import yaml

    from metis.interface.cli import schema_yaml

    schema = {
        "Unnamed: 0": {"type": "id"},
        "a#b, c: d": {"type": "nominal"},
        "size": {"type": "ordinal", "levels": ["S: small", "M #2", "L, large"]},
        "n": {"type": "discrete", "step": np.float64(1.0), "levels": None},
    }
    notes = {"Unnamed: 0": ["one value per row:\nlooks like an index"]}
    text = schema_yaml(schema, notes)
    assert yaml.safe_load(text) == {
        "schema": {
            "Unnamed: 0": {"type": "id"},
            "a#b, c: d": {"type": "nominal"},
            "size": {"type": "ordinal", "levels": ["S: small", "M #2", "L, large"]},
            "n": {"type": "discrete", "step": 1.0},
        }
    }
    # Order kept, notes as one-line comments before their column.
    lines = text.splitlines()
    assert lines[1] == "  # Unnamed: 0: one value per row: looks like an index"
    assert lines[2] == "  'Unnamed: 0': {type: id}"
    assert lines[3] == "  'a#b, c: d': {type: nominal}"


def test_infer_schema_cli_output_is_valid_yaml(tmp_path, capsys):
    import pandas as pd
    import yaml

    from metis.interface import cli

    df = pd.DataFrame(
        {
            "Unnamed: 0": range(60),
            "a#b, c: d": ["x: 1", "y # 2", "z, 3"] * 20,
            "v": [float(i % 7) + 0.5 for i in range(60)],
        }
    )
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    assert cli.main(["infer-schema", str(path)]) == 0
    parsed = yaml.safe_load(capsys.readouterr().out)
    assert list(parsed["schema"]) == ["Unnamed: 0", "a#b, c: d", "v"]


def _root_version() -> str:
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "version.py").read_text(encoding="utf-8")
    return re.search(r"__version__\s*=\s*[\"']([^\"']+)[\"']", text).group(1)


def test_version_comes_from_the_distribution_or_version_py(monkeypatch):
    import importlib.metadata as md

    import metis

    def missing(name):
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", missing)
    assert metis._resolve_version() == _root_version()  # a source checkout
    monkeypatch.setattr(md, "version", lambda name: "9.9.9" if name == "metis-val" else "")
    assert metis._resolve_version() == "9.9.9"  # an installed distribution


def test_cli_and_provenance_report_the_package_version(capsys):
    import importlib.metadata as md

    import metis
    from metis.interface import cli
    from metis.shared.provenance import metis_provenance

    try:
        expected = md.version("metis-val")
    except md.PackageNotFoundError:
        expected = _root_version()
    assert metis.__version__ == expected
    assert cli.main(["version"]) == 0
    assert capsys.readouterr().out.strip() == f"METIS {expected}"
    assert metis_provenance()["metis_version"] == expected


def test_sota_models_reuses_the_package_version():
    import metis

    sota = pytest.importorskip("metis.sota_models")
    assert sota.__version__ == metis.__version__
