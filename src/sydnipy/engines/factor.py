"""SYDNI Engine: latent factor synthesis (pure NumPy/SciPy)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm

from .._rng import make_rng
from ..calibration import (
    calibrate_measurement_structural_bundles,
    estimate_score_correlation,
    estimate_score_covariate_correlations,
)
from ..measurement import (
    apply_between_block_shrinkage,
    make_block_shrinkage_matrix,
    make_measurement_score_plan,
    make_measurement_structural_score_frame,
)
from ..noise import NoiseMethod
from ..retention import build_group_plan, compute_group_output_sizes, sample_group_feeder
from ..stats import (
    coerce_structural_input,
    empirical_quantile_map,
    make_structural_matrix,
    pairwise_cor,
    reconstruct_column,
    shrink_cormat,
    simulate_latent_gaussian,
    stabilize_correlation_matrix,
)
from ..validation import validate_engine_control, validate_factor_data
from .base import EngineResult

# Precomputed 20-point Gauss-Legendre nodes/weights for vectorized bivariate normal CDF.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(20)
_GL_HALF_X = 0.5 * (_GL_NODES + 1.0)
_GL_HALF_W = 0.5 * _GL_WEIGHTS


def _polychoric_pair(x: np.ndarray, y: np.ndarray) -> float:
    """Two-step Olsson (1979) polychoric correlation between two discrete vectors."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if xv.size < 4:
        return 0.0

    ux, xi = np.unique(xv, return_inverse=True)
    uy, yi = np.unique(yv, return_inverse=True)
    nx, ny = ux.size, uy.size
    if nx < 2 or ny < 2:
        return 0.0

    table = np.zeros((nx, ny), dtype=float)
    np.add.at(table, (xi, yi), 1.0)
    total = float(table.sum())
    if total <= 0:
        return 0.0

    # Mild continuity correction only for empty marginal cells
    px = np.cumsum(table.sum(axis=1))[:-1] / total
    py = np.cumsum(table.sum(axis=0))[:-1] / total
    px = np.clip(px, 1e-6, 1.0 - 1e-6)
    py = np.clip(py, 1e-6, 1.0 - 1e-6)
    tx_in = norm.ppf(px)
    ty_in = norm.ppf(py)
    phi_x = norm.cdf(tx_in)
    phi_y = norm.cdf(ty_in)
    base_prod = np.outer(phi_x, phi_y)
    aa = tx_in[:, None, None]  # (nx-1, 1, 1)
    bb = ty_in[None, :, None]  # (1, ny-1, 1)
    a2_plus_b2 = aa * aa + bb * bb
    two_ab = 2.0 * aa * bb

    def _bvn_cdf_grid(rho: float) -> np.ndarray:
        """Vectorized interior BVN CDF grid via Gauss-Legendre quadrature."""
        grid = np.zeros((nx + 1, ny + 1), dtype=float)
        grid[nx, :] = np.concatenate(([0.0], phi_y, [1.0]))
        grid[:, ny] = np.concatenate(([0.0], phi_x, [1.0]))
        if abs(rho) < 1e-12:
            grid[1:nx, 1:ny] = base_prod
            return grid
        t = rho * _GL_HALF_X  # (q,)
        denom = 1.0 - t * t
        sqrt_denom = np.sqrt(denom)
        exponent = -(a2_plus_b2 - two_ab * t[None, None, :]) / (2.0 * denom[None, None, :])
        integrand = np.exp(exponent) / sqrt_denom[None, None, :]
        integral = (rho / (2.0 * math.pi)) * np.tensordot(integrand, _GL_HALF_W, axes=([2], [0]))
        grid[1:nx, 1:ny] = np.clip(base_prod + integral, 0.0, 1.0)
        return grid

    def neg_loglik(rho: float) -> float:
        cdf_grid = _bvn_cdf_grid(rho)
        probs = (
            cdf_grid[1:, 1:]
            - cdf_grid[:-1, 1:]
            - cdf_grid[1:, :-1]
            + cdf_grid[:-1, :-1]
        )
        probs = np.clip(probs, 1e-12, 1.0)
        return float(-np.sum(table * np.log(probs)))

    res = minimize_scalar(neg_loglik, bounds=(-0.995, 0.995), method="bounded")
    return float(res.x) if res.success and math.isfinite(float(res.x)) else float(np.corrcoef(xv, yv)[0, 1])


def _polychoric_matrix(mat: np.ndarray) -> np.ndarray:
    p = mat.shape[1]
    cor = np.eye(p, dtype=float)
    for i in range(p):
        for j in range(i + 1, p):
            val = _polychoric_pair(mat[:, i], mat[:, j])
            if not math.isfinite(val):
                val = 0.0
            cor[i, j] = cor[j, i] = val
    return stabilize_correlation_matrix(cor)


def _estimate_item_correlation(
    data: pd.DataFrame, variables: Sequence[str], correlation_method: str
) -> np.ndarray:
    mat = make_structural_matrix(data, list(variables))
    if correlation_method == "polychoric":
        try:
            # Cap pairwise polychoric calls to reasonable cardinality; fallback to Pearson on error
            if all(len(np.unique(mat[np.isfinite(mat[:, j]), j])) <= 12 for j in range(mat.shape[1])):
                return _polychoric_matrix(mat)
        except Exception:
            pass
    return stabilize_correlation_matrix(pairwise_cor(mat))


def _fit_minres_fa(cor_mat: np.ndarray, n_factors: int) -> dict[str, Any]:
    """Unrotated minimum-residual (MINRES) factor extraction via L-BFGS-B.

    Minimizes ``sum_{i != j} (R_ij - (L L^T)_ij)^2`` matching ``psych::fa(fm='minres', rotate='none')``.
    """
    r_mat = stabilize_correlation_matrix(cor_mat)
    p = r_mat.shape[0]
    m = max(1, min(int(n_factors), p - 1))

    # SMC-initialized reduced correlation matrix
    try:
        inv_diag = np.diag(np.linalg.inv(r_mat))
        smc = np.clip(1.0 - 1.0 / np.maximum(inv_diag, 1e-8), 0.0, 0.99)
    except np.linalg.LinAlgError:
        smc = np.full(p, 0.5)
    r_red = r_mat.copy()
    np.fill_diagonal(r_red, smc)
    eigvals, eigvecs = np.linalg.eigh(r_red)
    order = np.argsort(eigvals)[::-1][:m]
    init_vals = np.maximum(eigvals[order], 1e-4)
    l0 = eigvecs[:, order] * np.sqrt(init_vals)

    off_mask = ~np.eye(p, dtype=bool)

    def objective(theta: np.ndarray) -> float:
        load = theta.reshape(p, m)
        resid = r_mat - load @ load.T
        diff = resid[off_mask]
        loss = float(np.sum(diff * diff))
        # Soft Heywood penalty when communalities exceed 0.995
        h2 = np.sum(load * load, axis=1)
        excess = np.maximum(h2 - 0.995, 0.0)
        return loss + 100.0 * float(np.sum(excess * excess))

    bounds = [(-0.999, 0.999)] * (p * m)
    opt = minimize(objective, l0.ravel(), method="L-BFGS-B", bounds=bounds)
    loadings = opt.x.reshape(p, m)

    # Enforce unit-norm constraint / cap communalities safely
    h2 = np.sum(loadings * loadings, axis=1)
    too_high = h2 > 0.995
    if np.any(too_high):
        loadings[too_high] *= np.sqrt(0.995 / h2[too_high])[:, None]
        h2 = np.sum(loadings * loadings, axis=1)

    uniquenesses = np.clip(1.0 - h2, 0.005, 0.999)
    return {
        "loadings": loadings,
        "phi": np.eye(m, dtype=float),
        "uniquenesses": uniquenesses,
        "converged": bool(opt.success),
        "objective": float(opt.fun),
    }


def _factor_measurement_aware(
    data: pd.DataFrame,
    variables: list[str],
    covariates: list[str] | None,
    round_int: bool,
    n_aug: int,
    ctrl: dict[str, Any],
    group_plan: Any,
    feed_data: pd.DataFrame,
    measurement_plan: Any,
    between_block_shrink: float,
    seed: int | float | None,
) -> EngineResult:
    norm_blocks = measurement_plan.normalized_blocks()

    def _fit_block(block_name: str, block_vars: list[str]) -> dict[str, Any]:
        cols = [coerce_structural_input(data[v]) for v in block_vars]
        active = [len(np.unique(c[np.isfinite(c)])) > 1 for c in cols]
        active_vars = [v for v, a in zip(block_vars, active, strict=True) if a]
        inactive_vars = [v for v, a in zip(block_vars, active, strict=True) if not a]

        if len(active_vars) < 2:
            return {
                "block": block_name,
                "variables": block_vars,
                "active_variables": active_vars,
                "inactive_variables": inactive_vars,
                "loadings": None,
                "uniquenesses": None,
                "correlation": None,
                "factor_fit": None,
                "fallback": True,
                "fallback_reason": "Fewer than two active items in the measurement block.",
                "measurement_model": "singleton" if len(block_vars) == 1 else "empirical",
            }
        try:
            cor_mat = _estimate_item_correlation(data, active_vars, str(ctrl["correlation_method"]))
            fa = _fit_minres_fa(cor_mat, n_factors=1)
        except Exception as exc:
            return {
                "block": block_name,
                "variables": block_vars,
                "active_variables": active_vars,
                "inactive_variables": inactive_vars,
                "loadings": None,
                "uniquenesses": None,
                "correlation": None,
                "factor_fit": None,
                "fallback": True,
                "fallback_reason": str(exc),
                "measurement_model": "empirical",
            }

        loadings = fa["loadings"][:, [0]]
        if float(np.nanmean(loadings[:, 0])) < 0.0:
            loadings = -loadings
        uniq = np.clip(fa["uniquenesses"], 0.01, 0.99)
        return {
            "block": block_name,
            "variables": block_vars,
            "active_variables": active_vars,
            "inactive_variables": inactive_vars,
            "loadings": pd.DataFrame(loadings, index=active_vars, columns=[block_name]),
            "uniquenesses": pd.Series(uniq, index=active_vars),
            "correlation": pd.DataFrame(cor_mat, index=active_vars, columns=active_vars),
            "factor_fit": fa,
            "fallback": False,
            "fallback_reason": None,
            "measurement_model": "one_factor",
        }

    block_models = {bname: _fit_block(bname, bvars) for bname, bvars in norm_blocks.items()}
    fallback_blocks = [b for b, m in block_models.items() if m["fallback"]]
    if fallback_blocks:
        warnings.warn(
            "The measurement-aware factor engine used empirical/singleton reconstruction "
            f"for these blocks: {', '.join(fallback_blocks)}.",
            UserWarning,
            stacklevel=2,
        )

    global_scores = make_measurement_structural_score_frame(data, measurement_plan)
    global_cor_raw = estimate_score_correlation(global_scores)
    global_cor_mat = apply_between_block_shrinkage(global_cor_raw.to_numpy(dtype=float), between_block_shrink)
    global_cor = pd.DataFrame(global_cor_mat, index=global_cor_raw.index, columns=global_cor_raw.columns)

    group_n = compute_group_output_sizes(group_plan.data, n_aug)
    feed_groups = {str(k): grp for k, grp in feed_data.groupby("group_id", sort=False)}
    obs_groups = {str(k): grp for k, grp in group_plan.data.groupby("group_id", sort=False)}
    eps = float(np.sqrt(np.finfo(float).eps))
    models: dict[str, Any] = {}
    chunks: list[pd.DataFrame] = []

    for i, g in enumerate(group_plan.groups):
        data_g = feed_groups[g]
        n_sample = group_n[g]

        try:
            g_scores = make_measurement_structural_score_frame(data_g, measurement_plan)
            g_cor_raw = estimate_score_correlation(g_scores)
        except Exception:
            g_cor_raw = global_cor_raw.copy()

        g_cor_shrunk = apply_between_block_shrinkage(g_cor_raw.to_numpy(dtype=float), between_block_shrink)
        block_cor = stabilize_correlation_matrix(
            shrink_cormat(g_cor_shrunk, global_cor.to_numpy(dtype=float), len(data_g))
        )

        lat_rng = make_rng(seed, offset=i)
        latent_blocks = simulate_latent_gaussian(n_sample, block_cor, rng=lat_rng)
        cols_out: dict[str, pd.Series] = {}

        for b_i, (bname, bvars) in enumerate(norm_blocks.items()):
            bm = block_models[bname]
            b_score = latent_blocks[:, b_i]
            if bm["fallback"]:
                j_rng = make_rng(seed, offset=1000 + i + b_i)
                for v in bvars:
                    if data_g[v].dropna().empty:
                        cols_out[v] = pd.Series([np.nan] * n_sample, name=v)
                        continue
                    jittered = b_score + j_rng.normal(0.0, 0.05, size=n_sample)
                    sd = float(np.std(jittered, ddof=1)) if n_sample >= 2 else 0.0
                    z = (jittered - float(np.mean(jittered))) / sd if sd > eps else np.zeros(n_sample)
                    mapped = empirical_quantile_map(norm.cdf(z), data_g[v])
                    if round_int:
                        mapped = reconstruct_column(mapped, data[v])
                    cols_out[v] = mapped.reset_index(drop=True)
                continue

            active_vars = bm["active_variables"]
            load_mat = bm["loadings"].to_numpy(dtype=float)  # (p_b, 1)
            uniq = bm["uniquenesses"].to_numpy(dtype=float)
            res_rng = make_rng(seed, offset=5000 + i + b_i)
            residuals = res_rng.normal(0.0, np.sqrt(uniq), size=(n_sample, len(active_vars)))
            latent_y = b_score[:, None] @ load_mat.T + residuals

            for j, v in enumerate(active_vars):
                lc = latent_y[:, j]
                sd = float(np.std(lc, ddof=1)) if n_sample >= 2 else 0.0
                z = (lc - float(np.mean(lc))) / sd if sd > eps else np.zeros(n_sample)
                mapped = empirical_quantile_map(norm.cdf(z), data_g[v])
                if round_int:
                    mapped = reconstruct_column(mapped, data[v])
                cols_out[v] = mapped.reset_index(drop=True)

            for v in bm["inactive_variables"]:
                obs_non = data_g[v].dropna()
                fill_val = np.nan if obs_non.empty else obs_non.iloc[0]
                s_fill = pd.Series([fill_val] * n_sample, name=v)
                if round_int:
                    s_fill = reconstruct_column(s_fill, data[v])
                cols_out[v] = s_fill.reset_index(drop=True)

        synth_df = pd.DataFrame({v: cols_out[v] for v in variables})
        if covariates is not None:
            cov_row = obs_groups[g].loc[:, covariates].iloc[[0]]
            cov_block = cov_row.iloc[np.zeros(n_sample, dtype=int)].reset_index(drop=True)
            synth_df = pd.concat([synth_df, cov_block], axis=1)

        fam_names = list(norm_blocks.keys())
        models[g] = {
            "measurement_mode": "block_one_factor_calibrated",
            "measurement_blocks": norm_blocks,
            "between_block_shrink": between_block_shrink,
            "block_models": block_models,
            "block_correlation": pd.DataFrame(block_cor, index=fam_names, columns=fam_names),
            "block_correlation_raw": g_cor_raw,
            "block_correlation_global": global_cor,
            "block_correlation_global_raw": global_cor_raw,
            "loadings": {b: m["loadings"] for b, m in block_models.items()},
            "uniquenesses": {b: m["uniquenesses"] for b, m in block_models.items()},
            "fallback": any(m["fallback"] for m in block_models.values()),
            "fallback_blocks": fallback_blocks,
            "fallback_reason": {b: (m["fallback_reason"] or "") for b, m in block_models.items()},
            "active_variables": list(dict.fromkeys(v for m in block_models.values() for v in m["active_variables"])),
            "inactive_variables": list(dict.fromkeys(v for m in block_models.values() for v in m["inactive_variables"])),
        }
        chunks.append(synth_df)

    synthetic_data_raw = pd.concat(chunks, ignore_index=True)
    cal_seed = (
        None
        if seed is None or not math.isfinite(float(seed))
        else float(seed) + len(measurement_plan.family_names) + 4000
    )
    bundle = calibrate_measurement_structural_bundles(
        data=synthetic_data_raw,
        measurement_plan=measurement_plan,
        target_cor=global_cor,
        seed=cal_seed,
        calibration_draws=25,
    )
    diag = bundle.diagnostics
    diag_covs = covariates or []

    shared_meta: dict[str, Any] = {
        "measurement_mode": "block_one_factor_calibrated",
        "measurement_blocks": norm_blocks,
        "leaf_blocks": measurement_plan.leaf_blocks,
        "structural_families": measurement_plan.structural_families,
        "ignored_composites": measurement_plan.ignored_composites,
        "between_block_shrink": between_block_shrink,
        "block_models": block_models,
        "block_correlation_global": global_cor,
        "block_correlation_global_raw": global_cor_raw,
        "structural_correlation_reference": "input_data",
        "structural_correlation_observed": global_cor_raw,
        "structural_correlation_target": global_cor,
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
            global_scores, data, diag_covs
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


def engine_factor(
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
    """Generate synthetic psychometric indicators using subgroup-aware latent factor models."""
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

    validate_factor_data(data, var_list)

    ctrl = {
        "n_factors": 1,
        "correlation_method": "polychoric",
        "extraction_method": "minres",
        "loading_shrink": 1.0,
        "uniqueness_floor": 0.1,
        "threshold_method": "empirical",
        **validate_engine_control(engine_control),
    }

    measurement_plan = (
        None
        if measurement_blocks is None
        else make_measurement_score_plan(measurement_blocks, var_list)
    )
    norm_blocks = None if measurement_plan is None else measurement_plan.normalized_blocks()
    if norm_blocks is not None and between_block_shrink is None:
        between_block_shrink = 0.5
    if norm_blocks is not None:
        make_block_shrinkage_matrix(var_list, norm_blocks, float(between_block_shrink))  # type: ignore[arg-type]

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

    if measurement_plan is not None:
        return _factor_measurement_aware(
            data=data,
            variables=var_list,
            covariates=cov_list,
            round_int=round_int,
            n_aug=n_aug,
            ctrl=ctrl,
            group_plan=group_plan,
            feed_data=feed_data,
            measurement_plan=measurement_plan,
            between_block_shrink=float(between_block_shrink),  # type: ignore[arg-type]
            seed=seed,
        )

    group_n = compute_group_output_sizes(group_plan.data, n_aug)
    feed_groups = {str(k): grp for k, grp in feed_data.groupby("group_id", sort=False)}
    obs_groups = {str(k): grp for k, grp in group_plan.data.groupby("group_id", sort=False)}
    aug_ratio = eff_n_aug / float(len(data))
    loading_mult = 1.0 / ((1.0 + aug_ratio) ** (float(k) * float(ctrl["loading_shrink"])))
    uniq_floor = min(0.95, float(ctrl["uniqueness_floor"]) * (1.0 + math.log1p(aug_ratio)))
    eps = float(np.sqrt(np.finfo(float).eps))

    models: dict[str, Any] = {}
    chunks: list[pd.DataFrame] = []

    for i, g in enumerate(group_plan.groups):
        data_g = feed_groups[g]
        n_sample = group_n[g]

        struct_cols = {v: coerce_structural_input(data_g[v]) for v in var_list}
        active_vars = [v for v in var_list if len(np.unique(struct_cols[v][np.isfinite(struct_cols[v])])) > 1]
        inactive_vars = [v for v in var_list if v not in active_vars]

        if inactive_vars:
            warnings.warn(
                f"The factor engine found zero-variance subgroup items in group '{g}' "
                "and will reconstruct them from their observed subgroup support: "
                f"{', '.join(inactive_vars)}.",
                UserWarning,
                stacklevel=2,
            )

        cols_out: dict[str, pd.Series] = {}
        fallback = False
        fallback_reason: str | None = None
        loadings_df: pd.DataFrame | None = None
        phi: np.ndarray | None = None
        uniq_s: pd.Series | None = None
        cor_mat: np.ndarray | None = None
        fa_fit: dict[str, Any] | None = None

        if len(active_vars) >= 2:
            try:
                cor_mat = _estimate_item_correlation(data_g, active_vars, str(ctrl["correlation_method"]))
                n_fac_eff = min(int(ctrl["n_factors"]), len(active_vars) - 1)
                fa_fit = _fit_minres_fa(cor_mat, n_factors=n_fac_eff)
                load_mat = fa_fit["loadings"] * loading_mult
                phi = stabilize_correlation_matrix(fa_fit["phi"])
                phi = stabilize_correlation_matrix(
                    np.eye(phi.shape[0]) * (1.0 - loading_mult) + phi * loading_mult
                )
                uniq = np.clip(fa_fit["uniquenesses"], uniq_floor, 0.99)

                lat_rng = make_rng(seed, offset=i)
                latent_f = simulate_latent_gaussian(n_sample, phi, rng=lat_rng)
                residuals = lat_rng.normal(0.0, np.sqrt(uniq), size=(n_sample, len(active_vars)))
                latent_y = latent_f @ load_mat.T + residuals

                for j, v in enumerate(active_vars):
                    lc = latent_y[:, j]
                    sd = float(np.std(lc, ddof=1)) if n_sample >= 2 else 0.0
                    z = (lc - float(np.mean(lc))) / sd if sd > eps else np.zeros(n_sample)
                    mapped = empirical_quantile_map(norm.cdf(z), data_g[v])
                    if round_int:
                        mapped = reconstruct_column(mapped, data[v])
                    cols_out[v] = mapped.reset_index(drop=True)

                loadings_df = pd.DataFrame(load_mat, index=active_vars)
                uniq_s = pd.Series(uniq, index=active_vars)
            except Exception as exc:
                fallback = True
                fallback_reason = str(exc)
        else:
            fallback = True
            fallback_reason = "Too few non-constant subgroup items remained for factor fitting."

        if fallback:
            warnings.warn(
                f"The factor engine fell back to empirical subgroup reconstruction for group '{g}'. "
                f"Reason: {fallback_reason}",
                UserWarning,
                stacklevel=2,
            )
            fb_rng = make_rng(seed, offset=1000 + i)
            for v in active_vars:
                u = fb_rng.uniform(0.0, 1.0, size=n_sample)
                mapped = empirical_quantile_map(u, data_g[v])
                if round_int:
                    mapped = reconstruct_column(mapped, data[v])
                cols_out[v] = mapped.reset_index(drop=True)

        for v in inactive_vars:
            obs_non = data_g[v].dropna()
            fill_val = np.nan if obs_non.empty else obs_non.iloc[0]
            s_fill = pd.Series([fill_val] * n_sample, name=v)
            if round_int:
                s_fill = reconstruct_column(s_fill, data[v])
            cols_out[v] = s_fill.reset_index(drop=True)

        synth_df = pd.DataFrame({v: cols_out[v] for v in var_list})
        if cov_list is not None:
            cov_row = obs_groups[g].loc[:, cov_list].iloc[[0]]
            cov_block = cov_row.iloc[np.zeros(n_sample, dtype=int)].reset_index(drop=True)
            synth_df = pd.concat([synth_df, cov_block], axis=1)

        models[g] = {
            "loadings": loadings_df,
            "phi": phi,
            "uniquenesses": uniq_s,
            "correlation": None if cor_mat is None else pd.DataFrame(cor_mat, index=active_vars, columns=active_vars),
            "factor_fit": fa_fit,
            "fallback": fallback,
            "fallback_reason": fallback_reason,
            "active_variables": active_vars,
            "inactive_variables": inactive_vars,
        }
        chunks.append(synth_df)

    return EngineResult(models=models, data=pd.concat(chunks, ignore_index=True))
