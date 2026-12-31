"""Automatic shrinkage, retention candidate sizing, and subgroup feeder builders."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from ._rng import make_rng
from .noise import NoiseMethod, add_noise


def compute_auto_shrinkage(n_obs: int, n_retained: int) -> float:
    """Return ``1 / (1 + n_retained / n_obs)``."""
    if n_obs < 1:
        raise ValueError("`n_obs` must be a single positive number.")
    if n_retained < 1:
        raise ValueError("`n_retained` must be a single positive number.")
    return float(1.0 / (1.0 + float(n_retained) / float(n_obs)))


def resolve_between_block_shrink(
    between_block_shrink: float | Literal["auto"] | None,
    n_obs: int,
    n_retained: int,
    auto_when_null: bool = False,
) -> tuple[float | None, str]:
    """Resolve ``between_block_shrink`` to ``(value, source)``."""
    if between_block_shrink is None:
        if not auto_when_null:
            return None, "legacy_none"
        return compute_auto_shrinkage(n_obs, n_retained), "auto_effective_augmentation"

    if isinstance(between_block_shrink, str) and between_block_shrink.lower() == "auto":
        return compute_auto_shrinkage(n_obs, n_retained), "auto_effective_augmentation"

    if (
        isinstance(between_block_shrink, bool)
        or not isinstance(between_block_shrink, (int, float, np.number))
        or math.isnan(float(between_block_shrink))
        or float(between_block_shrink) < 0.0
        or float(between_block_shrink) > 1.0
    ):
        raise ValueError(
            "`between_block_shrink` must be None, 'auto', or a single numeric value in [0, 1]."
        )

    return float(between_block_shrink), "user_specified"


def compute_retention_candidate_n(
    n_retained: int,
    prevalence: float,
    confidence: float = 0.999,
) -> int:
    """Negative-binomial candidate pool size ensuring ``n_retained`` target rows."""
    if not math.isfinite(prevalence) or prevalence <= 0.0 or prevalence > 1.0:
        raise ValueError("The observed retention-group prevalence must be in (0, 1].")
    if prevalence == 1.0:
        return int(n_retained)
    # R's stats::qnbinom(q, size=r, prob=p) and scipy.stats.nbinom.ppf(q, r, p)
    # both count failures before `r` successes.
    failures = int(nbinom.ppf(confidence, int(n_retained), float(prevalence)))
    return int(n_retained) + failures


def make_group_ids(data: pd.DataFrame, covariates: Sequence[str] | None = None) -> pd.Series:
    """Build deterministic subgroup string IDs across ``covariates`` (or ``'all'``)."""
    if not covariates:
        return pd.Series(["all"] * len(data), index=data.index, dtype="object")
    parts = [
        data[c].astype(object).where(~data[c].isna(), "NA").astype(str)
        for c in covariates
    ]
    if len(parts) == 1:
        return parts[0]
    combined = parts[0]
    for p in parts[1:]:
        combined = combined + "." + p
    return combined


@dataclass
class GroupPlan:
    data: pd.DataFrame  # copy with `group_id` column
    groups: list[str]
    proportions: pd.DataFrame  # columns: group_id, n, prop, target_n, syn
    min_group_n: int


def build_group_plan(
    data: pd.DataFrame,
    variables: Sequence[str],
    covariates: Sequence[str] | None,
    n_aug: int,
    min_group_n: int | None = None,
) -> GroupPlan:
    """Compute subgroup counts, target feeder sizes, and warn on sparse groups."""
    out = data.copy()
    gid = make_group_ids(out, covariates)
    out["group_id"] = gid

    eff_min = int(min_group_n) if min_group_n is not None else max(10, 2 * len(variables))
    counts = out.groupby("group_id", sort=True).size().rename("n").reset_index()
    n_obs = len(out)
    counts["prop"] = counts["n"] / float(n_obs)
    counts["target_n"] = np.maximum.reduce(
        [
            counts["n"].to_numpy(dtype=int),
            np.ceil(counts["prop"].to_numpy(dtype=float) * n_aug).astype(int),
            np.full(len(counts), eff_min, dtype=int),
        ]
    )
    counts["syn"] = np.maximum(
        counts["target_n"].to_numpy(dtype=int) - counts["n"].to_numpy(dtype=int),
        0,
    )

    sparse = counts.loc[counts["n"] < eff_min, "group_id"].astype(str).tolist()
    if sparse:
        shown = sparse[:10]
        hidden_n = len(sparse) - len(shown)
        hidden_text = f", and {hidden_n} more" if hidden_n > 0 else ""
        warnings.warn(
            f"Some covariate-defined subgroups are smaller than the recommended minimum "
            f"({eff_min}). Showing {len(shown)} of {len(sparse)} sparse subgroup(s): "
            f"{', '.join(shown)}{hidden_text}.",
            UserWarning,
            stacklevel=2,
        )

    groups = list(dict.fromkeys(out["group_id"].astype(str).tolist()))
    return GroupPlan(
        data=out,
        groups=groups,
        proportions=counts,
        min_group_n=eff_min,
    )


def sample_group_feeder(
    group_plan: GroupPlan,
    variables: Sequence[str],
    noise_method: NoiseMethod,
    c: float | Literal["auto"],
    p: float,
    f: float = 0.5,
    r: float = 1.0,
    round_int: bool = True,
    noise_bounds: tuple[float, float] | Sequence[float] | None = None,
    seed: int | float | None = None,
) -> pd.DataFrame:
    """Bootstrap noisy feeder rows per subgroup and pool them with observed rows."""
    syn_map = dict(
        zip(
            group_plan.proportions["group_id"].astype(str),
            group_plan.proportions["syn"].astype(int),
            strict=True,
        )
    )
    chunks: list[pd.DataFrame] = []
    for i, g in enumerate(group_plan.groups):
        data_g = group_plan.data[group_plan.data["group_id"].astype(str) == g]
        n_syn_g = syn_map.get(g, 0)
        if n_syn_g <= 0:
            continue
        rng_g = make_rng(seed, offset=i)
        idx = rng_g.integers(0, len(data_g), size=n_syn_g)
        chunks.append(data_g.iloc[idx].reset_index(drop=True))

    if not chunks:
        return group_plan.data.copy()

    sampled = pd.concat(chunks, ignore_index=True)
    noise_rng = make_rng(seed, offset=len(group_plan.groups) + 5000)
    noisy = add_noise(
        data=sampled,
        variables=list(variables),
        method=noise_method,
        c=c,
        p=p,
        f=f,
        r=r,
        round_int=round_int,
        bounds=noise_bounds,
        rng=noise_rng,
    )
    return pd.concat([group_plan.data, noisy], ignore_index=True)


def compute_group_output_sizes(grouped_data: pd.DataFrame, n_aug: int) -> dict[str, int]:
    """Allocate ``n_aug`` output rows proportionally across subgroups."""
    counts = grouped_data["group_id"].astype(str).value_counts(sort=True)
    props = counts / float(counts.sum())
    alloc = {str(g): int(np.round(float(p) * n_aug)) for g, p in props.items()}
    diff = int(n_aug) - sum(alloc.values())
    if diff != 0 and alloc:
        largest = max(alloc, key=lambda g: alloc[g])
        alloc[largest] += diff
    return alloc
