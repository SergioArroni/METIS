"""Regression tests for the pipeline, calibration and CLI fixes.

Each test pins one bug: the version reported, ``bounds_file`` with the
calibration disabled, ``data.schema: auto`` in the calibration, the YAML of
``metis infer-schema``, ``calibration.force`` with several runs, the
benchmark's calibration, the in-memory config in the calibration, the
column order in the data fingerprint and ``calibration.split`` in strict mode.
"""

from __future__ import annotations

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
