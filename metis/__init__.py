"""METIS: A modular framework for synthetic tabular data evaluation."""

from __future__ import annotations

from typing import Any


def _resolve_version() -> str:
    """The installed distribution's version, else the checkout's ``version.py``.

    ``version.py`` at the repository root is the single source (hatch reads
    it to build the package).  A source checkout without an installed
    ``metis-val`` reads it directly; anything else reports ``0+unknown``.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("metis-val")
    except PackageNotFoundError:
        pass
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    try:
        if (root / "pyproject.toml").is_file():  # a checkout, not site-packages
            text = (root / "version.py").read_text(encoding="utf-8")
            match = re.search(r"__version__\s*=\s*[\"']([^\"']+)[\"']", text)
            if match:
                return match.group(1)
    except OSError:
        pass
    return "0+unknown"


__version__ = _resolve_version()

__all__ = ["Evaluator", "evaluate_from_config"]


def __getattr__(name: str) -> Any:
    """Import the SDK on first use.

    ``import metis.domain`` stays light, and a missing dependency surfaces as
    the real ``ImportError`` (it used to be swallowed at import time, so
    ``from metis import Evaluator`` only said the name did not exist).
    """
    if name in __all__:
        from .interface import sdk

        return getattr(sdk, name)
    raise AttributeError(f"module 'metis' has no attribute {name!r}")
