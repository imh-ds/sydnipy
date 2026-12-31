"""SYDNI Engine: Bayesian additive regression trees (via pymc-bart)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._rng import derive_seed, make_rng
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
from ..mi import select_measurement_predictors, select_predictors
from ..noise import NoiseMethod, add_noise
from ..stats import (
    coerce_structural_input,
    make_numeric_design_matrix,
    make_predictor_frame,
    reconstruct_column,
)
from ..validation import (
    classify_bart_targets,
    require_optional,
    validate_engine_control,
)
from .base import EngineResult


def _fit_pymc_bart(
    x_train: np.ndarray,
    y_numeric: np.ndarray,
    num_trees: int,
    num_burn: int,
    num_draws: int,
    effective_k: float,
    effective_power: float,
    effective_base: float,
    seed: int | float | None,
) -> tuple[Any, np.ndarray]:
    """Fit a single BART model using ``pymc`` + ``pymc_bart`` and return ``(idata, draws)``."""
    pm = require_optional("pymc", "bart", "bart")
    pmb = require_optional("pymc_bart", "bart", "bart")

    y_sd = float(np.nanstd(y_numeric, ddof=1)) if len(y_numeric) >= 2 else 1.0
    if not math.isfinite(y_sd) or y_sd <= 0.0:
        y_sd = 1.0
    # Higher effective_k shrinks terminal-node uncertainty
    sigma_prior = max(y_sd / max(effective_k, 0.5), 1e-3)

    with pm.Model():
        mu = pmb.BART(
            "mu",
            X=x_train,
            Y=y_numeric,
            m=int(num_trees),
            alpha=float(effective_base),
            beta=float(effective_power),
        )
        sigma = pm.HalfNormal("sigma", sigma=sigma_prior)
        pm.Normal("obs", mu=mu, sigma=sigma, observed=y_numeric)
        idata = pm.sample(
            draws=int(num_draws),
            tune=int(num_burn),
            chains=1,
            cores=1,
            progressbar=False,
            random_seed=derive_seed(seed, 0),
        )

    mu_arr = np.asarray(idata.posterior["mu"].values, dtype=float)
    pp = mu_arr.reshape(-1, mu_arr.shape[-1])
    return idata, pp


def engine_bart(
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
    predictor_method: str = "random_information",
    predictor_k: int | None = None,
    replace: bool = True,
    n_aug: int | None = None,
    k: float = 2.0,
    engine_control: Mapping[str, Any] | None = None,
    measurement_blocks: Mapping[str, Any] | None = None,
    between_block_shrink: float | None = None,
    effective_n_aug: int | None = None,
    seed: int | float | None = None,
) -> EngineResult:
    """Generate synthetic data using regularized BART conditional models (``pymc-bart``)."""
    require_optional("pymc", "bart", "bart")
    require_optional("pymc_bart", "bart", "bart")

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

    target_info = classify_bart_targets(data, var_list)
    if target_info.ordinal_approx:
        warnings.warn(
            "`bart` identified ordinal-like synthesized columns and will treat them as numeric "
            "during fitting, then round/clamp them back to the observed support: "
            f"{', '.join(target_info.ordinal_approx)}.",
            UserWarning,
            stacklevel=2,
        )
    if target_info.numeric_ordinal:
        warnings.warn(
            "The following synthesized columns are not stored as Categorical class but look "
            "ordinal-like, so `bart` is treating them as numeric approximations: "
            f"{', '.join(target_info.numeric_ordinal)}.",
            UserWarning,
            stacklevel=2,
        )

    if predictor_k is None:
        predictor_k = max(1, round((len(var_list) - 1) / 3))
    predictor_k = min(int(predictor_k), max(len(var_list) - 1, 0))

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

    ctrl = {
        "num_trees": 50,
        "num_burn": 250,
        "num_draws": 250,
        "k_bart": 2.0,
        "power": 2.0,
        "base": 0.95,
        "binary_threshold": 0.5,
        "posterior_predictive": True,
        "residual_scale": 1.0,
        **validate_engine_control(engine_control),
    }
    res_scale = ctrl["residual_scale"]
    if isinstance(res_scale, bool) or not isinstance(res_scale, (int, float, np.number)) or math.isnan(float(res_scale)) or float(res_scale) < 0:
        raise ValueError("`engine_control['residual_scale']` must be a single non-negative numeric value.")
    res_scale = float(res_scale)

    samp_rng = make_rng(seed)
    idx = samp_rng.choice(len(data), size=n_aug, replace=replace)
    sampled_data = data.iloc[idx].reset_index(drop=True)
    feeder_data = add_noise(
        data=sampled_data,
        variables=var_list,
        method=noise_method,
        c=c,
        p=p,
        f=f,
        round_int=round_int,
        r=r,
        bounds=noise_bounds,
        rng=samp_rng,
    )

    aug_ratio = eff_n_aug / float(len(data))
    effective_k = float(ctrl["k_bart"]) * ((1.0 + aug_ratio) ** float(k))
    effective_power = float(ctrl["power"]) + math.log1p(aug_ratio)
    effective_base = min(0.99, float(ctrl["base"]) + 0.02 * math.log1p(aug_ratio))

    if norm_blocks is None:
        shared_donors: np.ndarray | dict[str, np.ndarray] = make_rng(
            seed, offset=len(var_list) + 1000
        ).integers(0, len(feeder_data), size=n_aug)
    else:
        shared_donors = {
            bname: make_rng(seed, offset=len(var_list) + 1000 + bi + 1).integers(
                0, len(feeder_data), size=n_aug
            )
            for bi, bname in enumerate(norm_blocks.keys())
        }

    bart_models: dict[str, dict[str, Any]] = {}
    synth_cols: dict[str, pd.Series] = {}
    eps = float(np.sqrt(np.finfo(float).eps))

    for i, target in enumerate(var_list):
        pred_rng = make_rng(seed, offset=i)
        if norm_blocks is None:
            preds = select_predictors(
                target=target,
                data=feeder_data,
                variables=var_list,
                predictor_method=predictor_method,
                predictor_k=predictor_k,
                rng=pred_rng,
            )
            roles: dict[str, Any] = {
                "predictors": preds,
                "within_block_predictors": [],
                "between_block_predictors": preds,
                "between_k": predictor_k,
                "target_block": None,
            }
        else:
            roles = select_measurement_predictors(
                target=target,
                data=feeder_data,
                variables=var_list,
                predictor_method=predictor_method,
                predictor_k=predictor_k,
                measurement_blocks=norm_blocks,
                between_block_shrink=float(between_block_shrink),  # type: ignore[arg-type]
                rng=pred_rng,
            )

        pred_cols = list(roles["predictors"]) + (cov_list or [])
        x_frame = make_predictor_frame(feeder_data, pred_cols)
        x_train = make_numeric_design_matrix(x_frame)
        y_numeric = coerce_structural_input(feeder_data[target])
        binary_target = target_info.kinds[target] == "binary"
        binary_levels: tuple[float, float] | None = None
        y_fit = y_numeric
        if binary_target:
            # Map any binary encoding ({0, 1}, {1, 2}, Categorical) to {0.0, 1.0}
            # so posterior probabilities lie naturally in [0, 1].
            uniq = np.sort(np.unique(coerce_structural_input(data[target])))
            lo_code, hi_code = float(uniq[0]), float(uniq[-1])
            binary_levels = (lo_code, hi_code)
            y_fit = (y_numeric == hi_code).astype(float)

        fit_obj, pp = _fit_pymc_bart(
            x_train=x_train,
            y_numeric=y_fit,
            num_trees=int(ctrl["num_trees"]),
            num_burn=int(ctrl["num_burn"]),
            num_draws=int(ctrl["num_draws"]),
            effective_k=effective_k,
            effective_power=effective_power,
            effective_base=effective_base,
            seed=derive_seed(seed, i),
        )

        draw_rng = make_rng(seed, offset=len(var_list) + i)
        rows = draw_rng.integers(0, pp.shape[0], size=pp.shape[1])
        raw = pp[rows, np.arange(pp.shape[1])].astype(float)

        if binary_target:
            if ctrl["posterior_predictive"]:
                probs = np.clip(raw, 0.0, 1.0)
                bin_draw = draw_rng.binomial(1, probs)
            else:
                bin_draw = (raw >= float(ctrl["binary_threshold"])).astype(int)
            assert binary_levels is not None
            raw = np.where(bin_draw == 1, binary_levels[1], binary_levels[0]).astype(float)
        elif ctrl["posterior_predictive"]:
            fitted_mean = np.nanmean(pp, axis=0)
            residuals = y_numeric - fitted_mean
            residuals[~np.isfinite(residuals)] = 0.0
            if residuals.size >= 2 and float(np.std(residuals, ddof=1)) > eps:
                residuals = residuals - float(np.mean(residuals))
                donors = (
                    shared_donors
                    if isinstance(shared_donors, np.ndarray)
                    else shared_donors[str(roles["target_block"])]
                )
                raw = raw + residuals[donors] * res_scale

        synth_cols[target] = reconstruct_column(raw, data[target]).reset_index(drop=True)
        bart_models[target] = {
            "model": fit_obj,
            "predictors": pred_cols,
            "predictor_roles": {
                "within_block_predictors": roles["within_block_predictors"],
                "between_block_predictors": roles["between_block_predictors"],
                "covariates": cov_list,
                "target_block": roles["target_block"],
                "between_k": roles["between_k"],
            },
        }

    synthetic_data = pd.DataFrame({v: synth_cols[v] for v in var_list})

    if measurement_plan is None:
        if cov_list is not None:
            synthetic_data = pd.concat(
                [synthetic_data, feeder_data.loc[:, cov_list].reset_index(drop=True)], axis=1
            )
        return EngineResult(
            models={v: m["model"] for v, m in bart_models.items()},
            data=synthetic_data,
        )

    obs_scores = make_measurement_structural_score_frame(data, measurement_plan)
    obs_cor_df = estimate_score_correlation(obs_scores)
    tgt_cor_mat = apply_between_block_shrinkage(
        obs_cor_df.to_numpy(dtype=float), float(between_block_shrink)  # type: ignore[arg-type]
    )
    tgt_cor_df = pd.DataFrame(tgt_cor_mat, index=obs_cor_df.index, columns=obs_cor_df.columns)

    cal_seed = (
        None
        if seed is None or not math.isfinite(float(seed))
        else float(seed) + len(var_list) + 4000
    )
    bundle = calibrate_measurement_structural_bundles(
        data=synthetic_data,
        measurement_plan=measurement_plan,
        target_cor=tgt_cor_df,
        seed=cal_seed,
        calibration_draws=25,
    )
    diag = bundle.diagnostics
    diag_covs = cov_list or []
    cov_obs = estimate_score_covariate_correlations(obs_scores, data, diag_covs)
    cov_raw = estimate_score_covariate_correlations(diag["scores_raw"], feeder_data, diag_covs)
    cov_cal = estimate_score_covariate_correlations(diag["scores"], feeder_data, diag_covs)

    final_data = bundle.data
    if cov_list is not None:
        final_data = pd.concat(
            [final_data.reset_index(drop=True), feeder_data.loc[:, cov_list].reset_index(drop=True)],
            axis=1,
        )

    model_output: dict[str, Any] = {
        v: {
            "model": m["model"],
            "predictors": m["predictors"],
            "predictor_roles": m["predictor_roles"],
            "measurement_mode": "block_bundle_calibrated_bart",
            "measurement_blocks": norm_blocks,
            "between_block_shrink": between_block_shrink,
        }
        for v, m in bart_models.items()
    }
    model_output["all"] = {
        "measurement_mode": "block_bundle_calibrated_bart",
        "measurement_blocks": norm_blocks,
        "leaf_blocks": measurement_plan.leaf_blocks,
        "structural_families": measurement_plan.structural_families,
        "ignored_composites": measurement_plan.ignored_composites,
        "between_block_shrink": between_block_shrink,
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
        "structural_covariate_correlation_observed": cov_obs,
        "structural_covariate_correlation_generated_raw": cov_raw,
        "structural_covariate_correlation_generated": cov_cal,
    }
    return EngineResult(models=model_output, data=final_data)
