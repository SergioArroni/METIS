"""Small config-handling helpers shared across pipeline and benchmark layers."""

from typing import Any


def none_safe(value: Any) -> Any:
    """Treat the YAML string ``"None"`` (case-insensitive) as Python ``None``.

    Many configs declare ``target: None`` but PyYAML loads it as the string
    ``"None"``. Use this helper consistently in loader and benchmark code
    paths instead of duplicating the same one-liner.
    """
    if isinstance(value, str) and value.strip().lower() == "none":
        return None
    return value


def config_from_source(source: Any) -> dict[str, Any]:
    """The METIS config *source* stands for, as a dict the caller may modify.

    *source* is a config mapping (deep-copied) or the path of a YAML file.
    The calibration takes either, so an in-memory config is calibrated with
    its own settings rather than with the file it was loaded from.
    """
    import copy
    from collections.abc import Mapping
    from pathlib import Path

    import yaml

    if isinstance(source, Mapping):
        return copy.deepcopy(dict(source))
    with Path(source).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
