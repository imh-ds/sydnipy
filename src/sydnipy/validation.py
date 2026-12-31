"""Input validation, column resolution, and dtype classification."""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def require_optional(package: str, extra: str, engine: str) -> Any:
    """Import an optional dependency or raise a clear ``ImportError``."""
    try:
        return importlib.import_module(package)
    except ImportError as exc:
        raise ImportError(
            f"The '{package}' package must be installed to use `engine='{engine}'`. "
            f"Install it with: pip install \"sydnipy[{extra}]\""
        ) from exc


def validate_engine_control(engine_control: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize ``engine_control`` to a mutable dict."""
    if engine_control is None:
        return {}
    if not isinstance(engine_control, Mapping):
        raise TypeError("`engine_control` must be None or a mapping.")
    return dict(engine_control)


def is_categorical(s: pd.Series) -> bool:
    return isinstance(s.dtype, pd.CategoricalDtype)


def is_ordered_categorical(s: pd.Series) -> bool:
    return isinstance(s.dtype, pd.CategoricalDtype) and bool(s.cat.ordered)


def is_supported_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype))


def is_supported_synthesized_dtype(s: pd.Series) -> bool:
    return is_supported_numeric(s) or is_categorical(s)


def validate_integer_like(s: pd.Series) -> bool:
    """Return True for categorical, integer, or whole-number float columns."""
    if is_categorical(s) or pd.api.types.is_integer_dtype(s.dtype):
        return True
    if not is_supported_numeric(s):
        return False
    arr = s.dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return True
    tol = float(np.sqrt(np.finfo(float).eps))
    return bool(np.all(np.abs(arr - np.round(arr)) < tol))


def validate_binary_like(s: pd.Series) -> bool:
    if is_categorical(s):
        return len(s.cat.categories) == 2
    return int(s.dropna().nunique()) == 2


def values_match(s: pd.Series, value: Any) -> np.ndarray:
    """Compare Series values against a scalar target, mirroring R's ``values_match``."""
    is_na = s.isna().to_numpy()
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)) or pd.isna(value):
        return is_na
    target = str(value)
    out = np.zeros(len(s), dtype=bool)
    non_na_idx = np.flatnonzero(~is_na)
    if non_na_idx.size > 0:
        str_vals = s.iloc[non_na_idx].astype(str).to_numpy()
        out[non_na_idx] = str_vals == target
    return out


def resolve_sydni_columns(
    data: pd.DataFrame,
    variables: Sequence[str] | None = None,
    covariates: Sequence[str] | None = None,
) -> tuple[list[str], list[str] | None]:
    """Validate and resolve synthesized variable and covariate column lists."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("`data` must be a pandas DataFrame.")

    data_names = list(data.columns)
    cov_list = None if covariates is None else list(covariates)
    if cov_list is not None and len(cov_list) == 0:
        cov_list = None

    if variables is None:
        cov_set = set(cov_list or [])
        var_list = [c for c in data_names if c not in cov_set]
    else:
        var_list = list(variables)

    if len(var_list) == 0:
        raise ValueError("`variables` must select at least one column.")

    missing_vars = [c for c in var_list if c not in data_names]
    if missing_vars:
        raise ValueError(
            f"`variables` contains columns not present in `data`: {', '.join(missing_vars)}."
        )

    if cov_list is not None:
        missing_covs = [c for c in cov_list if c not in data_names]
        if missing_covs:
            raise ValueError(
                f"`covariates` contains columns not present in `data`: {', '.join(missing_covs)}."
            )

    if len(var_list) != len(set(var_list)):
        raise ValueError("`variables` must not contain duplicates.")

    if cov_list is not None and len(cov_list) != len(set(cov_list)):
        raise ValueError("`covariates` must not contain duplicates.")

    if cov_list is not None:
        overlap = [c for c in var_list if c in cov_list]
        if overlap:
            raise ValueError(
                "Columns cannot be both synthesized and treated as covariates: "
                f"{', '.join(overlap)}."
            )

    return var_list, cov_list


def validate_sydni_data(
    data: pd.DataFrame,
    variables: Sequence[str],
    covariates: Sequence[str] | None = None,
) -> None:
    """Validate frame shape, column dtypes, missingness, and variance."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("`data` must be a pandas DataFrame.")
    if len(data) == 0:
        raise ValueError("`data` must contain at least one row.")

    unsupported = [v for v in variables if not is_supported_synthesized_dtype(data[v])]
    if unsupported:
        raise ValueError(
            f"Unsupported synthesized column types: {', '.join(unsupported)}. "
            "Synthesized columns must be numeric, integer, or pandas Categorical."
        )

    has_na = [v for v in variables if data[v].isna().any()]
    if has_na:
        raise ValueError(
            f"Synthesized columns must not contain missing values: {', '.join(has_na)}. "
            "Remove incomplete rows first (e.g. `data.dropna()`), or impute them."
        )

    zero_var = [v for v in variables if data[v].dropna().nunique() < 2]
    if zero_var:
        raise ValueError(
            "Synthesized columns must have at least two distinct non-missing values: "
            f"{', '.join(zero_var)}."
        )

    if covariates:
        bad_cov = [c for c in covariates if data[c].isna().any()]
        if bad_cov:
            warnings.warn(
                "Covariates contain missing values and may create sparse groups: "
                f"{', '.join(bad_cov)}.",
                UserWarning,
                stacklevel=2,
            )


@dataclass
class BartTargetInfo:
    kinds: dict[str, str]
    ordinal_approx: list[str]
    numeric_ordinal: list[str]


def classify_bart_targets(data: pd.DataFrame, variables: Sequence[str]) -> BartTargetInfo:
    """Classify synthesized columns for BART as binary, ordinal_approx, or continuous."""
    unsupported = [v for v in variables if not is_supported_synthesized_dtype(data[v])]
    if unsupported:
        raise ValueError(
            "`bart` only supports numeric, integer-like, or Categorical synthesized columns. "
            f"Unsupported columns: {', '.join(unsupported)}."
        )

    kinds: dict[str, str] = {}
    ordinal_approx: list[str] = []
    numeric_ordinal: list[str] = []

    for v in variables:
        s = data[v]
        if validate_binary_like(s):
            kinds[v] = "binary"
        elif is_categorical(s):
            kinds[v] = "ordinal_approx"
            ordinal_approx.append(v)
        elif validate_integer_like(s):
            kinds[v] = "ordinal_approx"
            ordinal_approx.append(v)
            numeric_ordinal.append(v)
        else:
            kinds[v] = "continuous"

    return BartTargetInfo(
        kinds=kinds,
        ordinal_approx=ordinal_approx,
        numeric_ordinal=numeric_ordinal,
    )


def validate_factor_data(data: pd.DataFrame, variables: Sequence[str]) -> None:
    bad = [v for v in variables if not (is_categorical(data[v]) or validate_integer_like(data[v]))]
    if bad:
        raise ValueError(
            "`factor` currently supports integer-like or Categorical psychometric indicators only. "
            f"Unsupported columns: {', '.join(bad)}."
        )


def validate_graphical_data(data: pd.DataFrame, variables: Sequence[str]) -> None:
    bad = [v for v in variables if not is_supported_synthesized_dtype(data[v])]
    if bad:
        raise ValueError(
            "`graphical` currently supports numeric, integer-like, or Categorical inputs only. "
            f"Unsupported columns: {', '.join(bad)}."
        )
