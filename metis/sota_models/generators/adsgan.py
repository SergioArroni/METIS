"""ADS-GAN (Yoon, Drumright & van der Schaar, 2020) — not implemented.

ADS-GAN adds an identifiability penalty to the generator loss (synthetic
records must not be closer to a real record than its nearest real neighbour)
and needs its own training loop; no shipped config uses it.  It is not
registered, and building it raises, so the name cannot silently stand for
another generator such as CTGAN.
"""

from .base import BaseGenerator


class ADSGANGenerator(BaseGenerator):
    """Placeholder that refuses to run (module docstring)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "ADS-GAN is not implemented in METIS; use 'ctgan' explicitly or add "
            "a real ADS-GAN implementation"
        )

    def fit(self, *args, **kwargs) -> None:  # pragma: no cover - unreachable
        raise NotImplementedError

    def generate(self, n_samples: int):  # pragma: no cover - unreachable
        raise NotImplementedError
