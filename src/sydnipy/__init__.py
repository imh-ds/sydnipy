"""SYDNI: Synthetic Data Augmentation with Noise-Informed Shrinkage."""

from __future__ import annotations

from .api import SydniResult, sydni
from .datasets import load_grit
from .engines.base import EngineResult
from .engines.copula import engine_copula
from .noise import add_noise, inject_noise

__version__ = "0.1.1"


def __getattr__(name: str):
    if name == "engine_graphical":
        from .engines.graphical import engine_graphical

        return engine_graphical
    if name == "engine_factor":
        from .engines.factor import engine_factor

        return engine_factor
    if name == "engine_bart":
        from .engines.bart import engine_bart

        return engine_bart
    if name == "engine_brm":
        from .engines.brm import engine_brm

        return engine_brm
    raise AttributeError(f"module 'sydnipy' has no attribute {name!r}")


__all__ = [
    "__version__",
    "EngineResult",
    "SydniResult",
    "add_noise",
    "engine_bart",
    "engine_brm",
    "engine_copula",
    "engine_factor",
    "engine_graphical",
    "inject_noise",
    "load_grit",
    "sydni",
]
