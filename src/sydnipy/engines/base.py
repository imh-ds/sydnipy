"""Shared engine result container."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class EngineResult:
    """Output returned by direct ``engine_*()`` calls."""

    models: dict[str, Any]
    data: pd.DataFrame

    def __getitem__(self, key: str) -> Any:
        if key == "models":
            return self.models
        if key == "data":
            return self.data
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(("models", "data"))

    def keys(self) -> list[str]:
        return ["models", "data"]
