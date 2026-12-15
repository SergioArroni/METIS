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


# ── calibration with the in-memory config, auto schemas, force ───────────


def _mixed(n: int, seed: int):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "c": rng.choice(["a", "b", "c"], size=n),
            "y": np.where(x > 0, "yes", "no"),
        }
    )


def _write_cfg(tmp_path, cfg, name="cfg.yaml") -> str:
    import yaml

    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def _base_cfg(tmp_path, **extra) -> dict:
    return {
        "data": {"schema": {"x": "continuous", "c": "nominal", "y": "nominal"}, "target": "y"},
        "metrics": ["fidelity.ks", "fidelity.tvd"],
        "reproducibility": {"seed": 0},
        "calibration": {"n_iterations": 2, "cache_dir": str(tmp_path / "cache")},
        **extra,
    }


class _SpyCalibrator:
    """Stands for ``MetricCalibrator`` in ``cache_manager``: records its template."""

    templates: list = []

    def __init__(self, *a, **k):
        pass

    def calibrate(self, real_data, config_template_path, **kwargs):
        from metis.calibrate import CalibrationBounds
        from metis.calibrate.core.calibrator import resolve_template_schema

        _SpyCalibrator.templates.append(resolve_template_schema(config_template_path, real_data))
        bounds = CalibrationBounds()
        bounds.set_bounds("fidelity.ks", 0.1, 0.9)
        return bounds


@pytest.fixture
def spy_calibrator(monkeypatch):
    from metis.calibrate.cache import cache_manager as cm

    _SpyCalibrator.templates = []
    monkeypatch.setattr(cm, "MetricCalibrator", _SpyCalibrator)
    return _SpyCalibrator


def test_config_fingerprint_of_a_dict_matches_its_file(tmp_path):
    import yaml

    from metis.calibrate.cache.fingerprint import compute_config_fingerprint

    path = _write_cfg(tmp_path, _base_cfg(tmp_path, benchmark={"split": [0.5, 0.25, 0.25]}))
    loaded = yaml.safe_load(open(path, encoding="utf-8"))
    assert compute_config_fingerprint(loaded) == compute_config_fingerprint(path)
    loaded["metrics"] = ["fidelity.ks"]
    assert compute_config_fingerprint(loaded) != compute_config_fingerprint(path)


def test_evaluate_dataframes_calibrates_with_the_in_memory_config(tmp_path, spy_calibrator):
    from metis.application.orchestrator import Orchestrator

    file_cfg = _base_cfg(tmp_path)
    path = _write_cfg(tmp_path, file_cfg)
    in_memory = {**file_cfg, "metrics": ["fidelity.ks"]}  # differs from the file
    Orchestrator().evaluate_dataframes(_mixed(90, 0), _mixed(90, 1), in_memory, config_path=path)

    (template,) = spy_calibrator.templates
    assert template["metrics"] == ["fidelity.ks"]  # the dict's, not the file's
    assert in_memory["calibration"]["n_iterations"] == 2  # caller's dict untouched
    (cached,) = (tmp_path / "cache").glob("bounds_*.json")
    from metis.calibrate import CalibrationBounds
    from metis.calibrate.cache.fingerprint import compute_config_fingerprint

    meta = CalibrationBounds.load(str(cached)).metadata
    assert meta["config_fingerprint"] == compute_config_fingerprint(in_memory)
    assert meta["metric_ids"] == ["fidelity.ks"]


def test_in_memory_evaluator_copies_the_config_dict(tmp_path):
    from metis.calibrate.utils import InMemoryEvaluator

    cfg = _base_cfg(tmp_path)
    evaluator = InMemoryEvaluator(cfg)
    assert "calibration" in cfg and "calibration" not in evaluator.config_template


def test_auto_schema_is_resolved_once_on_the_whole_real_table(tmp_path, spy_calibrator):
    from metis.application.orchestrator import Orchestrator
    from metis.infrastructure.typing import infer_schema

    cfg = _base_cfg(tmp_path)
    cfg["data"]["schema"] = "auto"
    path = _write_cfg(tmp_path, cfg)
    real = _mixed(90, 0)
    Orchestrator().evaluate_dataframes(real, _mixed(90, 1), cfg, config_path=path)

    (template,) = spy_calibrator.templates
    assert template["data"]["schema"] == infer_schema(real).schema


def test_calibration_with_an_auto_schema_runs(tmp_path):
    """``data.schema: auto`` made every calibration evaluation fail."""
    from metis.calibrate import MetricCalibrator

    cfg = _base_cfg(tmp_path)
    cfg["data"]["schema"] = "auto"
    path = _write_cfg(tmp_path, cfg)
    bounds = MetricCalibrator().calibrate(_mixed(300, 0), path, n_iterations=2, sample_size=100)
    assert bounds.get_bounds("fidelity.ks") is not None


def test_cli_calibrate_resolves_an_auto_schema(tmp_path, spy_calibrator):
    from metis.infrastructure.typing import infer_schema
    from metis.interface import cli

    real = _mixed(90, 0)
    real.to_csv(tmp_path / "real.csv", index=False)
    cfg = _base_cfg(tmp_path)
    cfg["data"].update(schema="auto", real=str(tmp_path / "real.csv"), synthetic="unused.csv")
    assert cli.main(["calibrate", "-c", _write_cfg(tmp_path, cfg)]) == 0
    (template,) = spy_calibrator.templates
    assert template["data"]["schema"] == infer_schema(real).schema


def test_force_with_several_runs_calibrates_once(tmp_path, monkeypatch):
    from metis.application.orchestrator import Orchestrator
    from metis.application.pipeline import calibrator as calibrator_mod
    from metis.calibrate import CalibrationBounds

    calls = []

    class _Manager:
        def __init__(self, *a, **k):
            pass

        def get_or_calibrate(self, real_data, **kwargs):
            calls.append(kwargs["force_recalibrate"])
            bounds = CalibrationBounds()
            bounds.set_bounds("fidelity.ks", 0.1, 0.9)
            return bounds

    monkeypatch.setattr(calibrator_mod, "CacheManager", _Manager)
    _mixed(90, 0).to_csv(tmp_path / "real.csv", index=False)
    _mixed(90, 1).to_csv(tmp_path / "synth.csv", index=False)
    cfg = _base_cfg(tmp_path, evaluation={"n_runs": 3})
    cfg["calibration"]["force"] = True
    cfg["data"].update(real=str(tmp_path / "real.csv"), synthetic=str(tmp_path / "synth.csv"))
    cfg["report"] = {"formats": ["json"], "output_dir": str(tmp_path / "rep")}
    summary = Orchestrator().run(_write_cfg(tmp_path, cfg))
    assert calls == [True]  # once, forced, for the three runs
    assert summary.artifacts["n_runs"] == 3


def test_benchmark_calibration_honours_force_cache_dir_and_split(tmp_path, monkeypatch):
    from metis.application.pipeline import calibrator as calibrator_mod
    from metis.calibrate import CalibrationBounds

    sota = pytest.importorskip("metis.sota_models.comparison.orchestrator")
    inits, calls = [], []

    class _Manager:
        def __init__(self, *a, **k):
            inits.append(k)

        def get_or_calibrate(self, real_data, **kwargs):
            calls.append(kwargs)
            bounds = CalibrationBounds()
            bounds.set_bounds("fidelity.ks", 0.1, 0.9)
            bounds.set_metadata("cache_key", "k")
            return bounds

        def find_cache_path(self, key):
            return None

    monkeypatch.setattr(calibrator_mod, "CacheManager", _Manager)
    _mixed(150, 0).to_csv(tmp_path / "real.csv", index=False)
    cfg = _base_cfg(tmp_path)
    cfg["data"]["real"] = str(tmp_path / "real.csv")
    cfg["calibration"].update(force=True, base_seed=5)
    cfg["benchmark"] = {
        "output_dir": str(tmp_path / "out"),
        "n_runs": 1,
        "split": [0.5, 0.25, 0.25],
        "generators": [{"name": "real_data", "params": {}}],
    }
    sota.BenchmarkOrchestrator(_write_cfg(tmp_path, cfg)).run_benchmark()

    first = calls[0]
    assert inits[0]["cache_dir"] == str(tmp_path / "cache")
    assert first["force_recalibrate"] is True and first["base_seed"] == 5
    # The benchmark section stays in the calibration's config: its split is the calibration's.
    assert first["config"]["benchmark"]["split"] == [0.5, 0.25, 0.25]
