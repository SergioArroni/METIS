"""METIS: A modular framework for synthetic tabular data evaluation."""

from __future__ import annotations

from typing import Any


def _resolve_version() -> str:
    """The installed distribution's version, else the checkout's ``version.py``.

    ``version.py`` at the repository root is the single source (hatch reads
    it to build the package).  A source checkout without an installed
    ``metis-val`` reads it directly; anything else reports ``0+unknown``.
    """
    # Imported here so they do not become attributes of the ``metis`` package.
    import re  # noqa: PLC0415
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    try:
        return version("metis-val")
    except PackageNotFoundError:
        pass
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
    the real ``ImportError`` (swallowing it at import time would leave
    ``from metis import Evaluator`` saying only that the name does not exist).
    """
    if name in __all__:
        from .interface import sdk

        return getattr(sdk, name)
    raise AttributeError(f"module 'metis' has no attribute {name!r}")
