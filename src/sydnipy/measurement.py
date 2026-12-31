"""Measurement-block hierarchy parsing, shrinkage matrices, and score frames."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .stats import (
    coerce_structural_input,
    stabilize_correlation_matrix,
    standardize_score,
)


@dataclass
class StructuralFamily:
    leaf_blocks: list[str]
    variables: list[str]
    source: str  # "plain" | "lower" | "higher" | "singleton"


@dataclass
class MeasurementPlan:
    leaf_blocks: dict[str, list[str]]
    structural_families: dict[str, StructuralFamily]
    family_names: list[str]
    leaf_to_family: dict[str, str]
    ignored_composites: list[str]
    input_type: str  # "plain" | "cscore"

    def normalized_blocks(self) -> dict[str, list[str]]:
        """Map each final structural family name to its full item list."""
        return {name: list(self.structural_families[name].variables) for name in self.family_names}


def is_cscore_composite_list(x: Any) -> bool:
    """Return True if ``x`` follows the ``cscore::composite_list()`` structure."""
    if not isinstance(x, Mapping):
        return False
    lower = x.get("lower")
    higher = x.get("higher")
    return isinstance(lower, Mapping) and (higher is None or isinstance(higher, Mapping))


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _merge_higher_order_blocks(composite_list: Mapping[str, Any]) -> dict[str, list[str]]:
    lower: Mapping[str, Sequence[str]] = composite_list["lower"]
    higher: Mapping[str, Sequence[str]] | None = composite_list.get("higher")
    if not higher:
        return {k: list(v) for k, v in lower.items()}

    referenced_lower: list[str] = []
    for refs in higher.values():
        for r in refs:
            if r not in referenced_lower:
                referenced_lower.append(r)

    missing_lower = [r for r in referenced_lower if r not in lower]
    if missing_lower:
        raise ValueError(
            "`measurement_blocks['higher']` references lower-order composites not present "
            f"in `measurement_blocks['lower']`: {', '.join(missing_lower)}."
        )

    higher_blocks: dict[str, list[str]] = {}
    for name, lower_names in higher.items():
        merged: list[str] = []
        for ln in lower_names:
            merged.extend(lower[ln])
        higher_blocks[name] = _dedupe_preserve_order(merged)

    ref_set = set(referenced_lower)
    remaining_lower = {k: list(v) for k, v in lower.items() if k not in ref_set}
    return {**remaining_lower, **higher_blocks}


def as_measurement_blocks(
    measurement_blocks: Mapping[str, Any] | None,
    variables: Sequence[str],
) -> dict[str, list[str]] | None:
    """Normalize plain or ``cscore``-style block definitions with singletons."""
    if measurement_blocks is None:
        return None

    blocks = (
        _merge_higher_order_blocks(measurement_blocks)
        if is_cscore_composite_list(measurement_blocks)
        else dict(measurement_blocks)
    )

    if not blocks:
        raise ValueError("`measurement_blocks` must be None or a non-empty named mapping.")

    cleaned: dict[str, list[str]] = {}
    for name, items in blocks.items():
        if not isinstance(name, str) or name == "":
            raise ValueError("`measurement_blocks` keys must be non-empty strings.")
        if not isinstance(items, (list, tuple)) or not all(isinstance(v, str) for v in items):
            raise ValueError("Each `measurement_blocks` value must be a list of column names.")
        cleaned[name] = _dedupe_preserve_order(items)

    var_set = set(variables)
    all_items = [v for items in cleaned.values() for v in items]
    missing_items = [v for v in all_items if v not in var_set]
    if missing_items:
        raise ValueError(
            f"`measurement_blocks` contains items not present in `variables`: "
            f"{', '.join(_dedupe_preserve_order(missing_items))}."
        )

    seen: set[str] = set()
    dups: list[str] = []
    for v in all_items:
        if v in seen and v not in dups:
            dups.append(v)
        seen.add(v)
    if dups:
        raise ValueError(
            f"`measurement_blocks` items cannot appear in more than one final block: "
            f"{', '.join(dups)}."
        )

    unblocked = [v for v in variables if v not in seen]
    for v in unblocked:
        cleaned[v] = [v]
    return cleaned


def _validate_leaf_blocks(leaf_blocks: dict[str, list[str]], variables: Sequence[str]) -> None:
    if not leaf_blocks:
        return
    var_set = set(variables)
    all_items = [v for items in leaf_blocks.values() for v in items]
    missing = [v for v in all_items if v not in var_set]
    if missing:
        raise ValueError(
            f"`measurement_blocks` contains items not present in `variables`: "
            f"{', '.join(_dedupe_preserve_order(missing))}."
        )
    seen: set[str] = set()
    dups: list[str] = []
    for v in all_items:
        if v in seen and v not in dups:
            dups.append(v)
        seen.add(v)
    if dups:
        raise ValueError(
            "`measurement_blocks` items cannot appear in more than one measurement leaf block: "
            f"{', '.join(dups)}."
        )


def _add_singleton_leaf_blocks(
    leaf_blocks: dict[str, list[str]], variables: Sequence[str]
) -> dict[str, list[str]]:
    used = {v for items in leaf_blocks.values() for v in items}
    out = dict(leaf_blocks)
    for v in variables:
        if v not in used:
            out[v] = [v]
    return out


def _make_plan_object(
    leaf_blocks: dict[str, list[str]],
    structural_families: dict[str, StructuralFamily],
    ignored_composites: list[str],
    input_type: str,
) -> MeasurementPlan:
    if not leaf_blocks:
        raise ValueError("No synthesized variables were found in `measurement_blocks`.")
    if not structural_families:
        raise ValueError("No structural families could be formed from `measurement_blocks`.")

    seen: set[str] = set()
    dups: list[str] = []
    for fam in structural_families.values():
        for leaf in fam.leaf_blocks:
            if leaf in seen and leaf not in dups:
                dups.append(leaf)
            seen.add(leaf)
    if dups:
        raise ValueError(
            "Each lower-order measurement block can belong to only one final structural family: "
            f"{', '.join(dups)}."
        )

    leaf_to_family: dict[str, str] = {}
    for fam_name, fam in structural_families.items():
        for leaf in fam.leaf_blocks:
            leaf_to_family[leaf] = fam_name

    return MeasurementPlan(
        leaf_blocks=leaf_blocks,
        structural_families=structural_families,
        family_names=list(structural_families.keys()),
        leaf_to_family=leaf_to_family,
        ignored_composites=ignored_composites,
        input_type=input_type,
    )


def _make_cscore_measurement_plan(
    composite_list: Mapping[str, Any], variables: Sequence[str]
) -> MeasurementPlan:
    lower = composite_list.get("lower")
    higher = composite_list.get("higher")
    if not isinstance(lower, Mapping) or not lower:
        raise ValueError("`measurement_blocks['lower']` must be a non-empty mapping.")

    var_set = set(variables)
    ignored: list[str] = []
    leaf_blocks: dict[str, list[str]] = {}

    for block_name, items in lower.items():
        if not isinstance(block_name, str) or block_name == "":
            raise ValueError("`measurement_blocks['lower']` keys must be non-empty strings.")
        if not isinstance(items, (list, tuple)) or not all(isinstance(v, str) for v in items):
            raise ValueError("Each `measurement_blocks['lower']` value must be a list of strings.")
        deduped = _dedupe_preserve_order(items)
        in_vars = [v in var_set for v in deduped]
        if all(in_vars):
            leaf_blocks[block_name] = deduped
        elif not any(in_vars):
            ignored.append(block_name)
        else:
            raise ValueError(
                f"`measurement_blocks['lower']['{block_name}']` mixes synthesized and "
                "non-synthesized items. Either include all items in `variables` or remove "
                "the composite."
            )

    _validate_leaf_blocks(leaf_blocks, variables)

    structural_families: dict[str, StructuralFamily] = {}
    referenced_valid_lower: set[str] = set()

    if higher:
        if not isinstance(higher, Mapping):
            raise ValueError("`measurement_blocks['higher']` must be a mapping when supplied.")
        for fam_name, lower_refs in higher.items():
            if not isinstance(fam_name, str) or fam_name == "":
                raise ValueError("`measurement_blocks['higher']` keys must be non-empty strings.")
            if not isinstance(lower_refs, (list, tuple)) or not all(
                isinstance(r, str) for r in lower_refs
            ):
                raise ValueError(
                    "Each `measurement_blocks['higher']` value must be a list of strings."
                )
            deduped_refs = _dedupe_preserve_order(lower_refs)
            missing_lower = [r for r in deduped_refs if r not in lower]
            if missing_lower:
                raise ValueError(
                    "`measurement_blocks['higher']` references lower-order composites not "
                    f"present in `measurement_blocks['lower']`: {', '.join(missing_lower)}."
                )
            valid_refs = [r for r in deduped_refs if r in leaf_blocks]
            if not valid_refs:
                ignored.append(fam_name)
                continue
            fam_vars: list[str] = []
            for r in valid_refs:
                fam_vars.extend(leaf_blocks[r])
            structural_families[fam_name] = StructuralFamily(
                leaf_blocks=valid_refs,
                variables=_dedupe_preserve_order(fam_vars),
                source="higher",
            )
            referenced_valid_lower.update(valid_refs)

    for block_name in leaf_blocks:
        if block_name not in referenced_valid_lower:
            structural_families[block_name] = StructuralFamily(
                leaf_blocks=[block_name],
                variables=list(leaf_blocks[block_name]),
                source="lower",
            )

    leaf_blocks = _add_singleton_leaf_blocks(leaf_blocks, variables)
    existing_keys = set(lower.keys()) | set(structural_families.keys())
    for block_name, items in leaf_blocks.items():
        if block_name not in existing_keys:
            structural_families[block_name] = StructuralFamily(
                leaf_blocks=[block_name],
                variables=list(items),
                source="singleton",
            )

    return _make_plan_object(
        leaf_blocks=leaf_blocks,
        structural_families=structural_families,
        ignored_composites=_dedupe_preserve_order(ignored),
        input_type="cscore",
    )


def make_brm_measurement_plan(
    measurement_blocks: Mapping[str, Any] | None,
    variables: Sequence[str],
) -> MeasurementPlan | None:
    """Build a hierarchical ``MeasurementPlan`` (BRM ordering: higher before lower)."""
    if measurement_blocks is None:
        return None
    if is_cscore_composite_list(measurement_blocks):
        return _make_cscore_measurement_plan(measurement_blocks, variables)

    if not isinstance(measurement_blocks, Mapping) or not measurement_blocks:
        raise ValueError("`measurement_blocks` must be None or a non-empty named mapping.")

    leaf_blocks: dict[str, list[str]] = {}
    for name, items in measurement_blocks.items():
        if not isinstance(name, str) or name == "":
            raise ValueError("`measurement_blocks` keys must be non-empty strings.")
        if not isinstance(items, (list, tuple)) or not all(isinstance(v, str) for v in items):
            raise ValueError("Each `measurement_blocks` value must be a list of column names.")
        leaf_blocks[name] = _dedupe_preserve_order(items)

    _validate_leaf_blocks(leaf_blocks, variables)
    leaf_blocks = _add_singleton_leaf_blocks(leaf_blocks, variables)

    structural_families = {
        name: StructuralFamily(leaf_blocks=[name], variables=list(items), source="plain")
        for name, items in leaf_blocks.items()
    }
    return _make_plan_object(
        leaf_blocks=leaf_blocks,
        structural_families=structural_families,
        ignored_composites=[],
        input_type="plain",
    )


def make_measurement_score_plan(
    measurement_blocks: Mapping[str, Any] | None,
    variables: Sequence[str],
) -> MeasurementPlan | None:
    """Build a ``MeasurementPlan`` ordered ``lower``, ``higher``, ``singleton`` for ``cscore``."""
    plan = make_brm_measurement_plan(measurement_blocks, variables)
    if plan is not None and plan.input_type == "cscore":
        order = (
            [k for k, v in plan.structural_families.items() if v.source == "lower"]
            + [k for k, v in plan.structural_families.items() if v.source == "higher"]
            + [k for k, v in plan.structural_families.items() if v.source == "singleton"]
        )
        plan.structural_families = {k: plan.structural_families[k] for k in order}
        plan.family_names = order
    return plan


def make_block_shrinkage_matrix(
    variables: Sequence[str],
    measurement_blocks: Mapping[str, Sequence[str]],
    between_block_shrink: float = 0.5,
) -> pd.DataFrame:
    """Return a DataFrame with 1 on within-block/diagonal entries and ``between_block_shrink`` elsewhere."""
    if (
        isinstance(between_block_shrink, bool)
        or not isinstance(between_block_shrink, (int, float, np.number))
        or np.isnan(float(between_block_shrink))
        or float(between_block_shrink) < 0.0
        or float(between_block_shrink) > 1.0
    ):
        raise ValueError("`between_block_shrink` must be a single numeric value in [0, 1].")

    var_list = list(variables)
    lookup: dict[str, str | None] = {v: None for v in var_list}
    for bname, items in measurement_blocks.items():
        for v in items:
            if v in lookup:
                lookup[v] = bname

    p = len(var_list)
    mat = np.full((p, p), float(between_block_shrink), dtype=float)
    for i in range(p):
        bi = lookup[var_list[i]]
        for j in range(p):
            if i == j or (bi is not None and bi == lookup[var_list[j]]):
                mat[i, j] = 1.0
    return pd.DataFrame(mat, index=var_list, columns=var_list)


def apply_block_shrinkage(
    cor_mat: np.ndarray,
    shrinkage_matrix: pd.DataFrame,
    variables: Sequence[str] | None = None,
) -> np.ndarray:
    """Multiply off-diagonal between-block correlations by ``shrinkage_matrix`` and stabilize."""
    s_mat = (
        shrinkage_matrix.loc[list(variables), list(variables)].to_numpy(dtype=float)
        if variables is not None
        else shrinkage_matrix.to_numpy(dtype=float)
    )
    out = np.asarray(cor_mat, dtype=float) * s_mat
    np.fill_diagonal(out, 1.0)
    out = 0.5 * (out + out.T)
    return stabilize_correlation_matrix(out)


def restore_within_block_correlations(
    cor_mat: np.ndarray,
    reference_cor: np.ndarray,
    variables: Sequence[str],
    measurement_blocks: Mapping[str, Sequence[str]] | None,
) -> np.ndarray:
    """Restore each within-block submatrix from ``reference_cor``."""
    out = np.asarray(cor_mat, dtype=float).copy()
    if measurement_blocks is None:
        return out
    ref = np.asarray(reference_cor, dtype=float)
    pos = {v: i for i, v in enumerate(variables)}
    for items in measurement_blocks.values():
        idx = [pos[v] for v in items if v in pos]
        if len(idx) >= 2:
            ix = np.ix_(idx, idx)
            out[ix] = ref[ix]
    np.fill_diagonal(out, 1.0)
    return 0.5 * (out + out.T)


def apply_between_block_shrinkage(
    cor_mat: np.ndarray,
    between_block_shrink: float = 0.5,
) -> np.ndarray:
    """Uniformly scale off-diagonal correlations by ``between_block_shrink`` and stabilize."""
    if (
        isinstance(between_block_shrink, bool)
        or not isinstance(between_block_shrink, (int, float, np.number))
        or np.isnan(float(between_block_shrink))
        or float(between_block_shrink) < 0.0
        or float(between_block_shrink) > 1.0
    ):
        raise ValueError("`between_block_shrink` must be a single numeric value in [0, 1].")
    out = np.asarray(cor_mat, dtype=float).copy()
    out[~np.isfinite(out)] = 0.0
    out = 0.5 * (out + out.T)
    lam = float(between_block_shrink)
    off_diag = ~np.eye(out.shape[0], dtype=bool)
    out[off_diag] = out[off_diag] * lam
    np.fill_diagonal(out, 1.0)
    return stabilize_correlation_matrix(out)


def make_measurement_block_scores(
    data: pd.DataFrame,
    measurement_blocks: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Compute standardized composite scores for each block in ``measurement_blocks``."""
    cols: dict[str, np.ndarray] = {}
    for bname, items in measurement_blocks.items():
        item_list = list(items)
        if len(item_list) == 1:
            raw = coerce_structural_input(data[item_list[0]])
        else:
            z_cols = []
            for v in item_list:
                arr = coerce_structural_input(data[v])
                valid = arr[np.isfinite(arr)]
                if valid.size < 2:
                    z_cols.append(np.full(len(arr), np.nan, dtype=float))
                    continue
                sd = float(np.std(valid, ddof=1))
                eps = float(np.sqrt(np.finfo(float).eps))
                if not np.isfinite(sd) or sd <= eps:
                    z_cols.append(np.full(len(arr), np.nan, dtype=float))
                else:
                    z_cols.append((arr - float(np.mean(valid))) / sd)
            z_mat = np.column_stack(z_cols)
            with np.errstate(invalid="ignore"):
                raw = np.nanmean(z_mat, axis=1)
            raw[~np.isfinite(raw)] = np.nan
        cols[bname] = standardize_score(raw)
    return pd.DataFrame(cols, index=data.index)


def make_measurement_leaf_score_frame(
    data: pd.DataFrame,
    measurement_plan: MeasurementPlan,
) -> pd.DataFrame:
    return make_measurement_block_scores(data, measurement_plan.leaf_blocks)


def make_measurement_structural_score_frame(
    data: pd.DataFrame,
    measurement_plan: MeasurementPlan,
) -> pd.DataFrame:
    leaf_scores = make_measurement_leaf_score_frame(data, measurement_plan)
    cols: dict[str, np.ndarray] = {}
    for fam_name in measurement_plan.family_names:
        leaves = measurement_plan.structural_families[fam_name].leaf_blocks
        if len(leaves) == 1:
            raw = leaf_scores[leaves[0]].to_numpy(dtype=float)
        else:
            mat = leaf_scores[leaves].to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                raw = np.nanmean(mat, axis=1)
            raw[~np.isfinite(raw)] = np.nan
        cols[fam_name] = standardize_score(raw)
    return pd.DataFrame(cols, index=data.index)
