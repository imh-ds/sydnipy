"""Controlled noise injection for numeric, integer, and categorical variables."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

from ._rng import make_rng
from .validation import is_categorical, is_ordered_categorical, is_supported_numeric

NoiseMethod = Literal["truncnormal", "gaussian", "discrete", "random"]
_VALID_NOISE_METHODS = ("truncnormal", "gaussian", "discrete", "random")


def compute_c_for_p(x: pd.Series | np.ndarray, p: float) -> float:
    """Compute discrete noise scale ``c`` for target jump probability ``p`` in ``(0, 1)``."""
    del x
    if (
        isinstance(p, bool)
        or not isinstance(p, (int, float, np.number))
        or math.isnan(float(p))
        or float(p) <= 0.0
        or float(p) >= 1.0
    ):
        raise ValueError("`p` must be a single numeric value between 0 and 1.")
    return float(p)


def compute_c_for_f(f: float) -> float:
    """Compute continuous noise scale ``c = sqrt(f)`` for variance ratio ``f`` in ``(0, 1]``."""
    if (
        isinstance(f, bool)
        or not isinstance(f, (int, float, np.number))
        or math.isnan(float(f))
        or float(f) <= 0.0
        or float(f) > 1.0
    ):
        raise ValueError("`f` must be a single numeric value in (0, 1].")
    return float(math.sqrt(float(f)))


def _validate_noise_method(method: str) -> str:
    if method not in _VALID_NOISE_METHODS:
        raise ValueError(
            f"`method` must be one of {_VALID_NOISE_METHODS}, got {method!r}."
        )
    return method


def inject_noise(
    x: pd.Series | np.ndarray | Sequence[float | int],
    method: NoiseMethod = "truncnormal",
    c: float | Literal["auto"] = "auto",
    round_int: bool = True,
    p: float = 0.5,
    f: float = 0.5,
    r: float = 1.0,
    bounds: tuple[float, float] | Sequence[float] | None = None,
    seed: int | float | None = None,
    rng: np.random.Generator | None = None,
) -> pd.Series | np.ndarray:
    """Inject controlled noise into a single numeric, integer, or categorical variable.

    Mirrors ``sydni::inject_noise()`` (including the fixed ``na.rm = TRUE`` SD
    calculation from ``sydni`` commit ``7af49f4``).
    """
    method = _validate_noise_method(method)
    gen = rng if rng is not None else make_rng(seed)

    is_series = isinstance(x, pd.Series)
    s = x if is_series else pd.Series(x)
    n = len(s)

    if c == "auto":
        c_val = compute_c_for_p(s, p) if method == "discrete" else compute_c_for_f(f)
    else:
        if isinstance(c, bool) or not isinstance(c, (int, float, np.number)) or not math.isfinite(float(c)):
            raise ValueError("`c` must be 'auto' or a single finite numeric value.")
        c_val = float(c)
        if method == "discrete" and not (0.0 < c_val < 1.0):
            raise ValueError("`c` must be strictly between 0 and 1 when `method='discrete'`.")
        if method in ("gaussian", "truncnormal") and c_val <= 0.0:
            raise ValueError(f"`c` must be greater than 0 when `method={method!r}`.")

    is_cat = is_categorical(s)
    is_ord = is_ordered_categorical(s)
    is_int_dtype = bool(pd.api.types.is_integer_dtype(s.dtype))
    is_int = False

    if is_cat:
        is_int = True
        codes = s.cat.codes.to_numpy(dtype=float)
        # pandas codes are 0-based with -1 for NA; shift to 1-based to match R
        x_num = np.where(codes < 0, np.nan, codes + 1.0)
    elif is_int_dtype:
        is_int = True
        x_num = s.to_numpy(dtype=float, na_value=np.nan)
    elif is_supported_numeric(s):
        x_num = s.to_numpy(dtype=float, na_value=np.nan)
        valid = x_num[~np.isnan(x_num)]
        tol = float(np.sqrt(np.finfo(float).eps))
        if valid.size > 0 and np.all(np.abs(valid - np.round(valid)) < tol):
            is_int = True
            x_num = np.where(np.isnan(x_num), np.nan, np.round(x_num))
    else:
        raise TypeError("`x` must be integer, numeric, or pandas Categorical.")

    valid_num = x_num[~np.isnan(x_num)]
    if valid_num.size >= 2:
        sd_x = float(np.std(valid_num, ddof=1))
    else:
        sd_x = float("nan")
    if not math.isfinite(sd_x) or sd_x == 0.0:
        sd_x = 1.0

    if method == "discrete":
        if is_int:
            eps = gen.choice(
                np.array([-1.0, 0.0, 1.0]),
                size=n,
                replace=True,
                p=np.array([c_val / 2.0, 1.0 - c_val, c_val / 2.0]),
            )
        else:
            eps = gen.uniform(-c_val * sd_x, c_val * sd_x, size=n)
    elif method == "truncnormal":
        scale = c_val * sd_x
        raw = truncnorm.rvs(-1.0, 1.0, loc=0.0, scale=scale, size=n, random_state=gen)
        eps = np.round(raw) if is_int else raw
    elif method == "gaussian":
        raw = gen.normal(loc=0.0, scale=c_val * sd_x, size=n)
        eps = np.round(raw) if is_int else raw
    else:  # random
        raw = gen.uniform(-float(r), float(r), size=n)
        eps = np.round(raw) if is_int else raw

    x_new = x_num + eps

    if bounds is None:
        if valid_num.size > 0:
            lo = float(np.min(valid_num))
            hi = float(np.max(valid_num))
        else:
            lo, hi = -np.inf, np.inf
    else:
        lo, hi = float(bounds[0]), float(bounds[1])

    x_new = np.clip(x_new, lo, hi)
    if is_int and round_int:
        x_new = np.round(x_new)

    if is_cat:
        categories = s.cat.categories
        n_levels = len(categories)
        idx = np.clip(np.round(np.nan_to_num(x_new, nan=1.0)).astype(int), 1, n_levels) - 1
        values = np.asarray(categories)[idx].astype(object)
        values[np.isnan(x_new)] = np.nan
        result_s = pd.Series(
            pd.Categorical(values, categories=categories, ordered=is_ord),
            index=s.index,
            name=s.name,
        )
        return result_s if is_series else result_s.to_numpy()

    if (is_int_dtype or (is_supported_numeric(s) and is_int)) and round_int:
        if np.isnan(x_new).any():
            result_s = pd.Series(x_new, index=s.index, name=s.name).astype("Int64")
        else:
            result_s = pd.Series(x_new.astype(np.int64), index=s.index, name=s.name)
        return result_s if is_series else result_s.to_numpy()

    result_s = pd.Series(x_new.astype(float), index=s.index, name=s.name)
    return result_s if is_series else result_s.to_numpy()


def add_noise(
    data: pd.DataFrame,
    variables: Sequence[str] | None = None,
    method: NoiseMethod = "truncnormal",
    c: float | Literal["auto"] = "auto",
    round_int: bool = True,
    p: float = 0.5,
    f: float = 0.5,
    r: float = 1.0,
    bounds: tuple[float, float] | Sequence[float] | None = None,
    seed: int | float | None = None,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Apply ``inject_noise()`` column-wise to a copy of ``data``."""
    _validate_noise_method(method)
    gen = rng if rng is not None else make_rng(seed)
    out = data.copy()
    cols = list(out.columns) if variables is None else list(variables)
    for col in cols:
        out[col] = inject_noise(
            out[col],
            method=method,
            c=c,
            round_int=round_int,
            p=p,
            f=f,
            r=r,
            bounds=bounds,
            rng=gen,
        )
    return out
