"""Normalized mutual information and predictor selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from ._rng import make_rng
from .validation import is_categorical, is_supported_numeric


def _discretize_if_needed(s: pd.Series) -> np.ndarray:
    """Discretize numeric/categorical columns to integer codes for empirical MI."""
    if is_categorical(s):
        return s.cat.codes.to_numpy(dtype=int)

    if is_supported_numeric(s):
        arr = s.to_numpy(dtype=float)
        valid = arr[np.isfinite(arr)]
        unique_vals = np.unique(valid)
        if unique_vals.size <= 10:
            codes, _ = pd.factorize(s, use_na_sentinel=True)
            return codes.astype(int)

        breaks = np.unique(np.quantile(valid, np.linspace(0.0, 1.0, 6)))
        if breaks.size < 3:
            codes, _ = pd.factorize(s, use_na_sentinel=True)
            return codes.astype(int)

        # Match R's cut(..., breaks = breaks, include.lowest = TRUE)
        bins = np.searchsorted(breaks[1:-1], arr, side="right")
        bins = np.where(np.isfinite(arr), bins, -1)
        return bins.astype(int)

    raise TypeError("Mutual-information predictor selection supports numeric and Categorical columns only.")


def _empirical_entropy(labels: np.ndarray) -> float:
    """Empirical Shannon entropy in nats (matches ``infotheo::entropy``)."""
    n = len(labels)
    if n == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / float(n)
    return float(-np.sum(probs * np.log(probs)))


def _empirical_mi(x: np.ndarray, y: np.ndarray) -> float:
    """Empirical mutual information in nats (matches ``infotheo::mutinformation``)."""
    n = len(x)
    if n == 0:
        return 0.0
    _, x_idx = np.unique(x, return_inverse=True)
    _, y_idx = np.unique(y, return_inverse=True)
    nx = int(x_idx.max()) + 1
    ny = int(y_idx.max()) + 1
    joint_counts = np.zeros((nx, ny), dtype=float)
    np.add.at(joint_counts, (x_idx, y_idx), 1.0)

    pxy = joint_counts / float(n)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    mask = pxy > 0.0
    return float(np.sum(pxy[mask] * np.log(pxy[mask] / (px @ py)[mask])))


def normalized_mi_scores(
    target: str,
    data: pd.DataFrame,
    variables: Sequence[str],
) -> dict[str, float]:
    """Compute ``MI(target, var) / max(H(target), H(var))`` for other variables.

    Returns ``0.0`` when ``max(H(target), H(var)) == 0`` (matching ``sydni``
    commit ``7af49f4``).
    """
    others = [v for v in variables if v != target]
    target_x = _discretize_if_needed(data[target])
    h1 = _empirical_entropy(target_x)

    scores: dict[str, float] = {}
    for var in others:
        other_x = _discretize_if_needed(data[var])
        mi = _empirical_mi(target_x, other_x)
        h2 = _empirical_entropy(other_x)
        denom = max(h1, h2)
        if not math.isfinite(denom) or denom <= 0.0:
            scores[var] = 0.0
        else:
            scores[var] = float(max(0.0, mi / denom))
    return scores


def select_predictors(
    target: str,
    data: pd.DataFrame,
    variables: Sequence[str],
    predictor_method: str,
    predictor_k: int,
    rng: np.random.Generator | None = None,
) -> list[str]:
    """Select up to ``predictor_k`` predictor variables for ``target``."""
    others = [v for v in variables if v != target]
    if not others or (predictor_k <= 0 and predictor_method != "full"):
        return []

    if predictor_method == "full":
        return list(others)

    gen = rng if rng is not None else make_rng(None)
    k = min(int(predictor_k), len(others))

    if predictor_method == "random":
        chosen = gen.choice(others, size=k, replace=False)
        return [str(v) for v in chosen]

    nmi_values = normalized_mi_scores(target=target, data=data, variables=variables)
    nmi_sorted = sorted(nmi_values.keys(), key=lambda v: nmi_values[v], reverse=True)

    if predictor_method == "information":
        return nmi_sorted[:k]

    if predictor_method == "random_information":
        short_list = nmi_sorted[: min(k * 5, len(nmi_sorted))]
        chosen = gen.choice(short_list, size=min(k, len(short_list)), replace=False)
        return [str(v) for v in chosen]

    raise ValueError(
        "`predictor_method` must be one of 'random_information', 'random', 'information', or 'full'."
    )


def select_measurement_predictors(
    target: str,
    data: pd.DataFrame,
    variables: Sequence[str],
    predictor_method: str,
    predictor_k: int,
    measurement_blocks: dict[str, list[str]],
    between_block_shrink: float,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Select all within-block predictors plus shrunk between-block predictors."""
    target_block: str | None = None
    for bname, items in measurement_blocks.items():
        if target in items:
            target_block = bname
            break

    var_set = set(variables)
    if target_block is None:
        within_block: list[str] = []
    else:
        within_block = [v for v in measurement_blocks[target_block] if v != target and v in var_set]

    within_set = set(within_block)
    between_candidates = [v for v in variables if v != target and v not in within_set]
    between_k = min(
        len(between_candidates),
        max(0, int(math.floor(predictor_k * between_block_shrink))),
    )

    if between_k == 0 or not between_candidates:
        between_block: list[str] = []
    elif predictor_method == "full":
        between_block = between_candidates[:between_k]
    else:
        between_block = select_predictors(
            target=target,
            data=data,
            variables=[target, *between_candidates],
            predictor_method=predictor_method,
            predictor_k=between_k,
            rng=rng,
        )

    predictors = list(dict.fromkeys([*within_block, *between_block]))
    return {
        "predictors": predictors,
        "within_block_predictors": within_block,
        "between_block_predictors": between_block,
        "between_k": between_k,
        "target_block": target_block,
    }
