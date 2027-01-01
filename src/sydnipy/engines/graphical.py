"""SYDNI Engine: sparse Gaussian graphical synthesis."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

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
from ..noise import NoiseMethod
from ..retention import build_group_plan, compute_group_output_sizes, sample_group_feeder
from ..stats import (
    cov2cor,
    empirical_quantile_map,
    make_structural_matrix,
    pairwise_cor,
    reconstruct_column,
    simulate_gaussian_copula,
    stabilize_correlation_matrix,
)
from ..validation import (
    require_optional,
    validate_engine_control,
    validate_graphical_data,
)
from .base import EngineResult


def _nonparanormal_transform(mat: np.ndarray) -> np.ndarray:
    """Winsorized rank-normal transform matching ``huge::huge.npn(method='truncation')``."""
    arr = np.asarray(mat, dtype=float)
    n, p = arr.shape
    if n < 3 or p == 0:
        return arr.copy()
    delta = 1.0 / (4.0 * (n**0.25) * math.sqrt(math.pi * math.log(n)))
    out = np.zeros_like(arr, dtype=float)
    for j in range(p):
        col = arr[:, j]
        finite = np.isfinite(col)
        if finite.sum() < 2:
            continue
        vals = col[finite]
        ranks = rankdata(vals, method="average")
        u = ranks / float(len(vals) + 1)
        u = np.clip(u, delta, 1.0 - delta)
        z = norm.ppf(u)
        sd_z = float(np.std(z, ddof=1))
        if math.isfinite(sd_z) and sd_z > 0.0:
            z = (z - float(np.mean(z))) / sd_z
        out[finite, j] = z
    return out


def _scale_matrix(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        finite = np.isfinite(col)
        if finite.sum() < 2:
            continue
        vals = col[finite]
        sd = float(np.std(vals, ddof=1))
        if math.isfinite(sd) and sd > 0.0:
            out[finite, j] = (vals - float(np.mean(vals))) / sd
    return out


def _fit_glasso_path(
    latent_active: np.ndarray,
    selection: str,
    ebic_gamma_eff: float,
    lambda_fixed: float | None,
    pd_tol: float,
    n_lambda: int = 10,
    lambda_min_ratio: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit sparse precision matrix via ``sklearn.covariance.graphical_lasso``."""
    skcov = require_optional("sklearn.covariance", "graphical", "graphical")
    graphical_lasso = skcov.graphical_lasso

    n, p = latent_active.shape
    emp_cov = stabilize_correlation_matrix(pairwise_cor(latent_active), tol=pd_tol)

    if selection == "fixed_lambda":
        if lambda_fixed is None:
            raise ValueError(
                "`engine_control['lambda_fixed']` must be supplied when `selection='fixed_lambda'`."
            )
        lam = max(float(lambda_fixed), 1e-6)
        cov_est, prec_est = graphical_lasso(emp_cov, alpha=lam, mode="cd", max_iter=500)
        sigma = stabilize_correlation_matrix(cov2cor(cov_est), tol=pd_tol)
        return prec_est, sigma, {"criterion": "fixed_lambda", "lambda": lam, "opt_icov": prec_est}

    off_diag = np.abs(emp_cov[~np.eye(p, dtype=bool)])
    lam_max = float(np.max(off_diag)) if off_diag.size > 0 else 0.5
    lam_max = max(lam_max, 0.05)
    lam_min = max(float(lambda_min_ratio) * lam_max, 1e-4)
    lambdas = np.geomspace(lam_max, lam_min, num=max(2, int(n_lambda)))

    best_ebic = math.inf
    best_prec: np.ndarray | None = None
    best_lam = float(lambdas[0])

    triu_i, triu_j = np.triu_indices(p, k=1)
    for lam in lambdas:
        try:
            _, prec_est = graphical_lasso(emp_cov, alpha=float(lam), mode="cd", max_iter=500)
        except Exception:
            continue
        sign, logdet = np.linalg.slogdet(prec_est)
        if sign <= 0 or not math.isfinite(logdet):
            continue
        loglik = (n / 2.0) * (logdet - float(np.trace(emp_cov @ prec_est)))
        df = int(np.sum(np.abs(prec_est[triu_i, triu_j]) > 1e-6))
        ebic = -2.0 * loglik + df * math.log(max(n, 2)) + 4.0 * df * ebic_gamma_eff * math.log(max(p, 2))
        if ebic < best_ebic:
            best_ebic = ebic
            best_prec = prec_est
            best_lam = float(lam)

    if best_prec is None:
        raise RuntimeError("Graphical lasso failed across all candidate penalties.")

    cov_inv = np.linalg.inv(best_prec)
    sigma = stabilize_correlation_matrix(cov2cor(cov_inv), tol=pd_tol)
    return (
        best_prec,
        sigma,
        {
            "criterion": "ebic",
            "ebic_gamma": ebic_gamma_eff,
            "lambda": best_lam,
            "ebic": best_ebic,
            "opt_icov": best_prec,
            "path_lambdas": lambdas.tolist(),
        },
    )


def engine_graphical(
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
    k: float = 2.0,
    engine_control: Mapping[str, Any] | None = None,
    measurement_blocks: Mapping[str, Any] | None = None,
    between_block_shrink: float | None = None,
    effective_n_aug: int | None = None,
    seed: int | float | None = None,
) -> EngineResult:
    """Generate synthetic data using subgroup-aware sparse Gaussian graphical models."""
    require_optional("sklearn.covariance", "graphical", "graphical")

    if n_aug is None:
        n_aug = len(data)
    n_aug = int(n_aug)
    eff_n_aug = n_aug if effective_n_aug is None else int(effective_n_aug)

    cov_list = None if covariates is None else list(covariates)
    if cov_list is not None and len(cov_list) == 0:
        cov_list = None
    var_list = (
        [col for col in data.columns if col not in set(cov_list or [])]
        if variables is None
        else list(variables)
    )
    if len(var_list) < 1:
        raise ValueError("`variables` must contain at least one synthesized column.")

    validate_graphical_data(data, var_list)

    ctrl = {
        "transform": "nonparanormal",
        "selection": "ebic",
        "ebic_gamma": 0.5,
        "lambda_fixed": None,
        "n_lambda": 10,
        "lambda_min_ratio": 0.01,
        "pd_tol": 1e-8,
        **validate_engine_control(engine_control),
    }
    pd_tol = float(ctrl["pd_tol"])

    measurement_plan = (
        None
        if measurement_blocks is None
        else make_measurement_score_plan(measurement_blocks, var_list)
    )
    normalized_blocks = None if measurement_plan is None else measurement_plan.normalized_blocks()
    if normalized_blocks is not None and between_block_shrink is None:
        between_block_shrink = 0.5
    block_shrink_mat = (
        None
        if normalized_blocks is None
        else make_block_shrinkage_matrix(var_list, normalized_blocks, float(between_block_shrink))  # type: ignore[arg-type]
    )

    group_plan = build_group_plan(data, var_list, cov_list, n_aug)
    feed_data = sample_group_feeder(
        group_plan=group_plan,
        variables=var_list,
        noise_method=noise_method,
        c=c,
        p=p,
        f=f,
        r=r,
        round_int=round_int,
        noise_bounds=noise_bounds,
        seed=seed,
    )
    group_n = compute_group_output_sizes(group_plan.data, n_aug)
    aug_ratio = eff_n_aug / float(len(data))
    gamma_eff = min(1.0, float(ctrl["ebic_gamma"]) + 0.15 * math.log1p(aug_ratio) * float(k))

    global_struct = make_structural_matrix(data, var_list)
    global_latent = (
        _nonparanormal_transform(global_struct)
        if ctrl["transform"] == "nonparanormal"
        else _scale_matrix(global_struct)
    )
    cor_global_ref = stabilize_correlation_matrix(pairwise_cor(global_latent), tol=pd_tol)

    eps = float(np.sqrt(np.finfo(float).eps))
    feed_groups = {str(k): grp for k, grp in feed_data.groupby("group_id", sort=False)}
    obs_groups = {str(k): grp for k, grp in group_plan.data.groupby("group_id", sort=False)}
    models: dict[str, Any] = {}
    chunks: list[pd.DataFrame] = []

    for i, g in enumerate(group_plan.groups):
        data_g = feed_groups[g]
        n_sample = group_n[g]

        struct_mat = make_structural_matrix(data_g, var_list)
        latent_mat = (
            _nonparanormal_transform(struct_mat)
            if ctrl["transform"] == "nonparanormal"
            else _scale_matrix(struct_mat)
        )
        valid_sds = np.nanstd(latent_mat, axis=0, ddof=1) if len(latent_mat) >= 2 else np.zeros(len(var_list))
        active_mask = np.isfinite(valid_sds) & (valid_sds > eps)
        active_vars = [v for v, a in zip(var_list, active_mask, strict=True) if a]

        sigma = np.eye(len(var_list), dtype=float)
        precision_df: pd.DataFrame | None = None
        select_info: dict[str, Any] | None = None
        fallback = False

        if int(active_mask.sum()) >= 2:
            latent_active = latent_mat[:, active_mask]
            try:
                prec_active, sigma_active, select_info = _fit_glasso_path(
                    latent_active=latent_active,
                    selection=str(ctrl["selection"]),
                    ebic_gamma_eff=gamma_eff,
                    lambda_fixed=ctrl["lambda_fixed"],
                    pd_tol=pd_tol,
                    n_lambda=int(ctrl["n_lambda"]),
                    lambda_min_ratio=float(ctrl["lambda_min_ratio"]),
                )
                precision_df = pd.DataFrame(prec_active, index=active_vars, columns=active_vars)
            except Exception as exc:
                warnings.warn(
                    f"Graphical lasso fell back to empirical correlation for group '{g}': {exc}",
                    UserWarning,
                    stacklevel=2,
                )
                sigma_active = stabilize_correlation_matrix(pairwise_cor(latent_active), tol=pd_tol)
                fallback = True
            idx = np.flatnonzero(active_mask)
            sigma[np.ix_(idx, idx)] = sigma_active
        else:
            fallback = True

        sigma_raw = stabilize_correlation_matrix(sigma, tol=pd_tol)
        sigma_adj = sigma_raw.copy()
        if block_shrink_mat is not None:
            sigma_adj = apply_block_shrinkage(sigma_adj, block_shrink_mat, var_list)
            sigma_adj = restore_within_block_correlations(
                sigma_adj, cor_global_ref, var_list, normalized_blocks
            )
            sigma_adj = stabilize_correlation_matrix(sigma_adj, tol=pd_tol)
            sigma_adj = restore_within_block_correlations(
                sigma_adj, cor_global_ref, var_list, normalized_blocks
            )
        sigma_final = stabilize_correlation_matrix(sigma_adj, tol=pd_tol)

        sim_rng = make_rng(seed, offset=i)
        u_mat = simulate_gaussian_copula(n_sample, sigma_final, rng=sim_rng)
        cols_out: dict[str, pd.Series] = {}
        for j, v in enumerate(var_list):
            mapped = empirical_quantile_map(u_mat[:, j], data_g[v])
            if round_int:
                mapped = reconstruct_column(mapped, data[v])
            cols_out[v] = mapped.reset_index(drop=True)

        synth_df = pd.DataFrame(cols_out)
        if cov_list is not None:
            cov_row = obs_groups[g].loc[:, cov_list].iloc[[0]]
            cov_block = cov_row.iloc[np.zeros(n_sample, dtype=int)].reset_index(drop=True)
            synth_df = pd.concat([synth_df, cov_block], axis=1)

        models[g] = {
            "precision": precision_df,
            "correlation": pd.DataFrame(sigma_final, index=var_list, columns=var_list),
            "correlation_raw": pd.DataFrame(sigma_raw, index=var_list, columns=var_list),
            "correlation_measurement_adjusted": pd.DataFrame(sigma_adj, index=var_list, columns=var_list),
            "correlation_global_reference": pd.DataFrame(cor_global_ref, index=var_list, columns=var_list),
            "selection": select_info,
            "fallback": fallback,
            "active_variables": active_vars,
            "measurement_mode": "block_graphical_calibrated" if normalized_blocks is not None else None,
            "measurement_blocks": normalized_blocks,
            "between_block_shrink": between_block_shrink,
        }
        chunks.append(synth_df)

    synthetic_data_raw = pd.concat(chunks, ignore_index=True)

    if measurement_plan is None:
        return EngineResult(models=models, data=synthetic_data_raw)

    obs_family_scores = make_measurement_structural_score_frame(data, measurement_plan)
    obs_cor_df = estimate_score_correlation(obs_family_scores)
    tgt_cor_mat = apply_between_block_shrinkage(
        obs_cor_df.to_numpy(dtype=float), float(between_block_shrink)  # type: ignore[arg-type]
    )
    tgt_cor_df = pd.DataFrame(tgt_cor_mat, index=obs_cor_df.index, columns=obs_cor_df.columns)

    cal_seed = (
        None
        if seed is None or not math.isfinite(float(seed))
        else float(seed) + len(measurement_plan.family_names) + 4000
    )
    bundle = calibrate_measurement_structural_bundles(
        data=synthetic_data_raw,
        measurement_plan=measurement_plan,
        target_cor=tgt_cor_df,
        seed=cal_seed,
        calibration_draws=25,
    )
    diag = bundle.diagnostics
    diag_covs = cov_list or []

    shared_meta: dict[str, Any] = {
        "measurement_mode": "block_graphical_calibrated",
        "measurement_blocks": normalized_blocks,
        "leaf_blocks": measurement_plan.leaf_blocks,
        "structural_families": measurement_plan.structural_families,
        "ignored_composites": measurement_plan.ignored_composites,
        "between_block_shrink": between_block_shrink,
        "correlation_global_reference": pd.DataFrame(cor_global_ref, index=var_list, columns=var_list),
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
        "structural_covariate_correlation_observed": estimate_score_covariate_correlations(
            obs_family_scores, data, diag_covs
        ),
        "structural_covariate_correlation_generated_raw": estimate_score_covariate_correlations(
            diag["scores_raw"], synthetic_data_raw, diag_covs
        ),
        "structural_covariate_correlation_generated": estimate_score_covariate_correlations(
            diag["scores"], bundle.data, diag_covs
        ),
    }
    models["all"] = {**models["all"], **shared_meta} if "all" in models else shared_meta
    return EngineResult(models=models, data=bundle.data)
