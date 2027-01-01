"""SYDNI Engine: Gaussian copula with empirical margins."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._rng import make_rng
from ..calibration import (
    calibrate_measurement_structural_bundles,
    estimate_score_correlation,
    estimate_score_covariate_correlations,
)
from ..measurement import (
    apply_between_block_shrinkage,
    apply_block_shrinkage,
    make_block_shrinkage_matrix,
    make_measurement_score_plan,
    make_measurement_structural_score_frame,
    restore_within_block_correlations,
)
from ..noise import NoiseMethod, add_noise
from ..retention import make_group_ids
from ..stats import (
    cor_shrink,
    empirical_quantile_map,
    make_structural_matrix,
    reconstruct_column,
    shrink_cormat,
    simulate_gaussian_copula,
    stabilize_correlation_matrix,
)
from ..validation import is_supported_numeric, validate_engine_control
from .base import EngineResult


def engine_copula(
    data: pd.DataFrame,
    variables: Sequence[str] | None = None,
    covariates: Sequence[str] | None = None,
    noise_method: NoiseMethod = "truncnormal",
    c: float | Literal["auto"] = "auto",
    round_int: bool = True,
    p: float = 0.5,
    f: float = 0.5,
    r: float = 1.0,
    noise_bounds: tuple[float, float] | Sequence[float] | None = None,
    n_aug: int | None = None,
    engine_control: Mapping[str, Any] | None = None,
    measurement_blocks: Mapping[str, Any] | None = None,
    between_block_shrink: float | None = None,
    effective_n_aug: int | None = None,
    seed: int | float | None = None,
) -> EngineResult:
    """Generate synthetic data using subgroup-aware Gaussian copulas with empirical margins.

    Mirrors ``sydni::engine_copula()`` (including commit ``7af49f4`` fixes: ``f``
    forwarding, categorical/factor coercion before ``cor_shrink()``, and numeric-only
    min/max clamping).
    """
    del effective_n_aug
    if n_aug is None:
        n_aug = len(data)
    n_aug = int(n_aug)

    ctrl = {
        "feeder_min_multiplier": 10.0,
        "feeder_include_observed": None,
        **validate_engine_control(engine_control),
    }

    mult = ctrl["feeder_min_multiplier"]
    if isinstance(mult, bool) or not isinstance(mult, (int, float, np.number)) or math.isnan(float(mult)) or float(mult) <= 0:
        raise ValueError("`engine_control['feeder_min_multiplier']` must be a positive numeric value.")
    mult = float(mult)

    fio = ctrl["feeder_include_observed"]
    if fio is not None and not isinstance(fio, bool):
        raise ValueError("`engine_control['feeder_include_observed']` must be None, True, or False.")

    cov_list = None if covariates is None else list(covariates)
    if cov_list is not None and len(cov_list) == 0:
        cov_list = None
    var_list = (
        [col for col in data.columns if col not in set(cov_list or [])]
        if variables is None
        else list(variables)
    )

    implicit_singletons = measurement_blocks is None and between_block_shrink is not None
    if implicit_singletons:
        effective_blocks: Mapping[str, Any] | None = {v: [v] for v in var_list}
        measurement_blocks_source: str | None = "implicit_singletons"
        shrinkage_scope: str | None = "all_synthesized_variables"
        measurement_mode: str | None = "singleton_copula_calibrated"
    elif measurement_blocks is not None:
        effective_blocks = measurement_blocks
        measurement_blocks_source = "user_supplied"
        shrinkage_scope = "between_structural_families"
        measurement_mode = "block_copula_calibrated"
    else:
        effective_blocks = None
        measurement_blocks_source = None
        shrinkage_scope = None
        measurement_mode = None

    measurement_plan = (
        None
        if effective_blocks is None
        else make_measurement_score_plan(effective_blocks, var_list)
    )
    normalized_blocks = None if measurement_plan is None else measurement_plan.normalized_blocks()

    if normalized_blocks is not None and between_block_shrink is None:
        between_block_shrink = 0.5

    block_shrink_mat = (
        None
        if normalized_blocks is None
        else make_block_shrinkage_matrix(var_list, normalized_blocks, float(between_block_shrink))  # type: ignore[arg-type]
    )

    work = data.copy()
    work["group_id"] = make_group_ids(work, cov_list)
    groups = list(dict.fromkeys(work["group_id"].astype(str).tolist()))

    cor_global_ref = cor_shrink(make_structural_matrix(work, var_list))
    cor_global = cor_global_ref.copy()
    if block_shrink_mat is not None:
        cor_global = apply_block_shrinkage(cor_global, block_shrink_mat, var_list)
        cor_global = restore_within_block_correlations(
            cor_global, cor_global_ref, var_list, normalized_blocks
        )
        cor_global = stabilize_correlation_matrix(cor_global)

    n_obs = len(work)
    counts = work.groupby("group_id", sort=True).size()
    sampled_chunks: list[pd.DataFrame] = []
    for i, g in enumerate(groups):
        data_g = work[work["group_id"].astype(str) == g]
        n_g = int(counts.loc[g])
        prop_g = n_g / float(n_obs)
        final_n = math.ceil(prop_g * n_aug)
        target_n = max(final_n, math.ceil(mult * len(var_list)))
        syn_n = final_n if n_g >= target_n else (target_n - n_g)
        if syn_n <= 0:
            continue
        rng_g = make_rng(seed, offset=i)
        idx = rng_g.integers(0, len(data_g), size=syn_n)
        sampled_chunks.append(data_g.iloc[idx].reset_index(drop=True))

    if sampled_chunks:
        sampled_data = pd.concat(sampled_chunks, ignore_index=True)
        noise_rng = make_rng(seed, offset=len(groups) + 5000)
        noisy_data = add_noise(
            data=sampled_data,
            variables=var_list,
            method=noise_method,
            c=c,
            p=p,
            f=f,
            r=r,
            round_int=round_int,
            bounds=noise_bounds,
            rng=noise_rng,
        )
    else:
        noisy_data = work.iloc[0:0].copy()

    include_observed = (cov_list is not None) if fio is None else fio
    if include_observed and len(noisy_data) > 0:
        feed_data = pd.concat([work, noisy_data], ignore_index=True)
    elif include_observed:
        feed_data = work.copy()
    else:
        feed_data = noisy_data.copy()

    # Subgroup output allocation
    g_props = counts / float(n_obs)
    group_n = {str(g): int(np.round(float(g_props.loc[g]) * n_aug)) for g in groups}
    diff_n = n_aug - sum(group_n.values())
    if diff_n != 0 and group_n:
        largest = max(group_n, key=lambda g: group_n[g])
        group_n[largest] += diff_n

    models: dict[str, Any] = {}
    synth_chunks: list[pd.DataFrame] = []
    feed_groups = {str(k): grp for k, grp in feed_data.groupby("group_id", sort=False)}
    work_groups = {str(k): grp for k, grp in work.groupby("group_id", sort=False)}

    for i, g in enumerate(groups):
        data_g = feed_groups[g]
        n_sample = group_n[g]

        try:
            cor_group_raw = cor_shrink(make_structural_matrix(data_g, var_list))
        except Exception:
            cor_group_raw = cor_global.copy()

        if block_shrink_mat is not None:
            cor_group_raw = apply_block_shrinkage(cor_group_raw, block_shrink_mat, var_list)
            cor_group_raw = restore_within_block_correlations(
                cor_group_raw, cor_global_ref, var_list, normalized_blocks
            )
            cor_group_raw = stabilize_correlation_matrix(cor_group_raw)

        cor_shrunk = shrink_cormat(cor_group_raw, cor_global, len(data_g))
        if normalized_blocks is not None:
            cor_shrunk = restore_within_block_correlations(
                cor_shrunk, cor_global_ref, var_list, normalized_blocks
            )
        cor_shrunk = stabilize_correlation_matrix(cor_shrunk)
        if normalized_blocks is not None:
            cor_shrunk = restore_within_block_correlations(
                cor_shrunk, cor_global_ref, var_list, normalized_blocks
            )
            cor_shrunk = stabilize_correlation_matrix(cor_shrunk)

        cop_rng = make_rng(seed, offset=len(groups) + i)
        u_mat = simulate_gaussian_copula(n_sample, cor_shrunk, rng=cop_rng)

        cols_out: dict[str, pd.Series] = {}
        for j, v in enumerate(var_list):
            mapped = empirical_quantile_map(u_mat[:, j], data_g[v])
            if is_supported_numeric(mapped):
                obs_num = data[v].dropna().to_numpy(dtype=float)
                if obs_num.size > 0:
                    lo = float(np.min(obs_num))
                    hi = float(np.max(obs_num))
                    mapped = pd.Series(
                        np.clip(mapped.to_numpy(dtype=float), lo, hi), name=v
                    )
                if round_int:
                    mapped = reconstruct_column(mapped, data[v])
            cols_out[v] = mapped.reset_index(drop=True)

        synth_df = pd.DataFrame(cols_out)
        if cov_list is not None:
            cov_row = work_groups[g].loc[:, cov_list].iloc[[0]]
            cov_block = cov_row.iloc[np.zeros(n_sample, dtype=int)].reset_index(drop=True)
            synth_df = pd.concat([synth_df.reset_index(drop=True), cov_block], axis=1)

        cor_df = pd.DataFrame(cor_shrunk, index=var_list, columns=var_list)
        models[g] = {
            "copula": {"type": "normal", "dim": len(var_list), "dispstr": "un"},
            "correlation": cor_df,
            "margin": "empirical",
            "feeder_include_observed": include_observed,
            "feeder_min_multiplier": mult,
            "measurement_blocks": normalized_blocks,
            "between_block_shrink": between_block_shrink,
            "within_block_reference": "observed_global",
            "measurement_mode": measurement_mode,
            "measurement_blocks_source": measurement_blocks_source,
            "shrinkage_scope": shrinkage_scope,
        }
        synth_chunks.append(synth_df)

    synthetic_data_raw = pd.concat(synth_chunks, ignore_index=True)

    if measurement_plan is None:
        return EngineResult(models=models, data=synthetic_data_raw)

    obs_family_scores = make_measurement_structural_score_frame(work, measurement_plan)
    obs_cor_df = estimate_score_correlation(obs_family_scores)
    tgt_cor_mat = apply_between_block_shrinkage(
        obs_cor_df.to_numpy(dtype=float), float(between_block_shrink)  # type: ignore[arg-type]
    )
    tgt_cor_df = pd.DataFrame(
        tgt_cor_mat, index=obs_cor_df.index, columns=obs_cor_df.columns
    )

    cal_seed = None if seed is None or not math.isfinite(float(seed)) else float(seed) + len(measurement_plan.family_names) + 4000
    bundle = calibrate_measurement_structural_bundles(
        data=synthetic_data_raw,
        measurement_plan=measurement_plan,
        target_cor=tgt_cor_df,
        seed=cal_seed,
        calibration_draws=25,
    )
    diag = bundle.diagnostics
    diag_covs = cov_list or []
    cov_cor_obs = estimate_score_covariate_correlations(obs_family_scores, work, diag_covs)
    cov_cor_raw = estimate_score_covariate_correlations(diag["scores_raw"], synthetic_data_raw, diag_covs)
    cov_cor_cal = estimate_score_covariate_correlations(diag["scores"], bundle.data, diag_covs)

    shared_meta: dict[str, Any] = {
        "measurement_mode": measurement_mode,
        "measurement_blocks_source": measurement_blocks_source,
        "shrinkage_scope": shrinkage_scope,
        "measurement_blocks": normalized_blocks,
        "leaf_blocks": measurement_plan.leaf_blocks,
        "structural_families": measurement_plan.structural_families,
        "ignored_composites": measurement_plan.ignored_composites,
        "between_block_shrink": between_block_shrink,
        "correlation_global_reference": pd.DataFrame(cor_global_ref, index=var_list, columns=var_list),
        "correlation_global_adjusted": pd.DataFrame(cor_global, index=var_list, columns=var_list),
        "structural_correlation_reference": "input_data",
        "structural_correlation_observed": obs_cor_df,
        "structural_correlation_target": tgt_cor_df,
        "structural_correlation_generated_raw": diag["correlation_raw"],
        "structural_correlation_generated": diag["correlation"],
        "structural_correlation_error_raw": diag["error_raw"],
        "structural_correlation_error_calibrated": diag["error"],
        "structural_correlation_max_error_raw": diag["max_error_raw"],
        "structural_correlation_max_error_calibrated": diag["max_error"],
        "score_calibration_mode": "iman_conover_family_bundle",
        "score_calibration_draws": diag["draws"],
        "score_calibration_selected_draw": diag["selected_draw"],
        "score_calibration_fallback_reason": diag["fallback_reason"],
        "within_family_correlation_change": diag["within_family_correlation_change"],
        "within_family_correlation_max_change": diag["within_family_correlation_max_change"],
        "covariate_calibration_scope": "diagnostic_only",
        "structural_covariate_correlation_observed": cov_cor_obs,
        "structural_covariate_correlation_generated_raw": cov_cor_raw,
        "structural_covariate_correlation_generated": cov_cor_cal,
    }
    if "all" in models:
        models["all"] = {**models["all"], **shared_meta}
    else:
        models["all"] = shared_meta

    return EngineResult(models=models, data=bundle.data)
