"""Deterministic RNG helpers that never mutate global NumPy/Python state."""

from __future__ import annotations

import math

import numpy as np


def _is_valid_seed(seed: int | float | None) -> bool:
    if seed is None:
        return False
    if isinstance(seed, bool):
        return False
    if isinstance(seed, (int, np.integer)):
        return True
    if isinstance(seed, (float, np.floating)):
        return math.isfinite(seed)
    return False


def make_rng(seed: int | float | None = None, offset: int = 0) -> np.random.Generator:
    """Return an isolated ``numpy.random.Generator``.

    When ``seed`` is ``None`` or non-finite (matching R's ``seed = NA``), an
    unseeded generator is returned. Otherwise ``int(seed) + offset`` is used
    (modulo ``2**32`` if negative so ``SeedSequence`` accepts it cleanly).
    """
    if not _is_valid_seed(seed):
        return np.random.default_rng()
    effective = int(seed) + int(offset)
    if effective < 0:
        effective = effective % (2**32)
    return np.random.default_rng(effective)


def derive_seed(seed: int | float | None, offset: int) -> int | None:
    """Compute a child integer seed, preserving ``None`` when unseeded."""
    if not _is_valid_seed(seed):
        return None
    return int(seed) + int(offset)
