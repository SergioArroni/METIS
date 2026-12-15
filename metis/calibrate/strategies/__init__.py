"""Calibration strategies (strategy pattern).

- UpperBoundStrategy: real vs real (split-half)
- LowerBoundStrategy: real vs noise (uniform random)
- BaseCalibrationStrategy: shared logic (parallelism, merging, logging)
"""

from .lower_bound import LowerBoundStrategy
from .upper_bound import UpperBoundStrategy

__all__ = ["UpperBoundStrategy", "LowerBoundStrategy"]
