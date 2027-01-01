"""SYDNI Engine: Bayesian regression models (via bambi + pymc)."""

from __future__ import annotations

import math
import os
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._rng import derive_seed, make_rng
from ..calibration import (
    calibrate_structural_score_correlations,
    estimate_score_correlation,
)
from ..measurement import (
    MeasurementPlan,
    apply_between_block_shrinkage,
    make_brm_measurement_plan,
    make_measurement_leaf_score_frame,
    make_measurement_structural_score_frame,
)
from ..mi import select_predictors
from ..noise import NoiseMethod, add_noise
from ..stats import (
    reconstruct_column,
    sample_coherent_gaussian_epred_column,
    stabilize_covariance_matrix,
)
from ..validation import (
    is_categorical,
    is_ordered_categorical,
    is_supported_numeric,
    require_optional,
)
from .base import EngineResult


def guess_family(y: pd.Series) -> str:
    """Recommend a ``bambi`` family name for response column ``y``."""
    if is_categorical(y):
        if len(y.cat.categories) == 2:
            return "bernoulli"
        if is_ordered_categorical(y):
            return "cumulative"
        return "categorical"

    if is_supported_numeric(y):
        obs = y.dropna().to_numpy(dtype=float)
        if obs.size == 0:
            return "gaussian"
        tol = float(np.sqrt(np.finfo(float).eps))
        is_int = bool(np.all(np.abs(obs - np.round(obs)) < tol))
        if is_int:
            unique_vals = int(np.unique(obs).size)
            min_val = float(np.min(obs))
            max_val = float(np.max(obs))
            if 2 <= unique_vals <= 7 and min_val == 1.0 and max_val <= 7.0:
                return "cumulative"
            if np.all(obs >= 0.0):
                mean_y = float(np.mean(obs))
                var_y = float(np.var(obs, ddof=1)) if obs.size >= 2 else 0.0
                if var_y > mean_y * 1.5:
                    return "negativebinomial"
                return "poisson"
        if np.all((obs > 0.0) & (obs < 1.0)):
            return "beta"
        return "gaussian"

    raise TypeError("Unrecognized or unsupported variable type.")


def assign_families(
    data: pd.DataFrame,
    variables: Sequence[str] | None = None,
    manual_families: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign family names for each variable, honoring manual overrides."""
    vars_ = list(data.columns) if variables is None else list(variables)
    manual = manual_families or {}
    return {v: (manual[v] if v in manual else guess_family(data[v])) for v in vars_}


def estimate_intercept_prior(
    y: pd.Series, sd_scale: float = 2.0, family: Any = None
) -> dict[str, float] | None:
    """Return Gaussian empirical intercept prior parameters, or ``None`` for non-Gaussian."""
    if is_categorical(y) or not is_supported_numeric(y):
        return None
    if family is not None and str(family).lower() != "gaussian":
        return None
    obs = y.dropna().to_numpy(dtype=float)
    if obs.size < 2:
        return None
    return {
        "mu": float(np.mean(obs)),
        "sigma": max(float(np.std(obs, ddof=1)) * float(sd_scale), 1e-6),
    }


def estimate_shrinkage_prior(
    n_obs: int, n_syn: int, base_sd: float = 10.0, k: float = 1.0
) -> dict[str, float]:
    """Return dynamic zero-centered normal slope prior width."""
    ratio = float(n_syn) / float(n_obs)
    shrink_sd = float(base_sd) / ((1.0 + ratio) ** float(k))
    return {"mu": 0.0, "sigma": max(shrink_sd, 1e-8)}


def _is_prior_safe_term(data: pd.DataFrame, term: str) -> bool:
    if term not in data.columns:
        return False
    s = data[term]
    is_safe_dtype = is_supported_numeric(s) or bool(pd.api.types.is_bool_dtype(s.dtype))
    return is_safe_dtype and bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", term))


def make_brm_role_priors(
    data: pd.DataFrame,
    within_block_predictors: Sequence[str],
    between_block_predictors: Sequence[str],
    covariates: Sequence[str] | None,
    base_sd: float,
    shrink_sd: float,
    between_block_shrink: float,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Build role-specific slope priors, falling back to global shrinkage if any term is unsafe."""
    covs = list(covariates or [])
    rhs = list(dict.fromkeys([*within_block_predictors, *between_block_predictors, *covs]))
    unsafe = [t for t in rhs if not _is_prior_safe_term(data, t)]
    if unsafe:
        return (
            {"common": {"mu": 0.0, "sigma": float(shrink_sd)}},
            {
                "prior_mode": "global_fallback",
                "same_block_sd": float("nan"),
                "between_block_sd": float("nan"),
                "covariate_sd": float("nan"),
                "fallback_terms": unsafe,
            },
        )

    same_sd = float(base_sd)
    between_sd = max(float(shrink_sd) * float(between_block_shrink), 1e-8)
    cov_sd = float(shrink_sd)
    priors: dict[str, dict[str, float]] = {}
    for term in within_block_predictors:
        priors[term] = {"mu": 0.0, "sigma": same_sd}
    for term in between_block_predictors:
        priors[term] = {"mu": 0.0, "sigma": between_sd}
    for term in covs:
        priors[term] = {"mu": 0.0, "sigma": cov_sd}
    return (
        priors,
        {
            "prior_mode": "role_specific",
            "same_block_sd": same_sd,
            "between_block_sd": between_sd,
            "covariate_sd": cov_sd,
            "fallback_terms": [],
        },
    )


def make_brm_score_column_map(family_names: Sequence[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for name in family_names:
        safe = re.sub(r"[^A-Za-z0-9_]", "_", name)
        col = f"sydni_brm_score_{safe}"
        idx = 1
        while col in used:
            idx += 1
            col = f"sydni_brm_score_{safe}_{idx}"
        used.add(col)
        mapping[name] = col
    return mapping


def make_brm_structural_residual_donors(
    n_obs: int,
    n_aug: int,
    family_names: Sequence[str],
    seed: int | float | None = None,
) -> dict[str, np.ndarray]:
    if n_obs <= 0:
        raise ValueError("`n_obs` must be positive.")
    if n_aug < 0:
        raise ValueError("`n_aug` must be non-negative.")
    return {
        name: make_rng(seed, offset=i).integers(0, n_obs, size=n_aug)
        for i, name in enumerate(family_names)
    }


def simulate_brm_leaf_scores(
    synthetic_family_scores: pd.DataFrame,
    observed_family_scores: pd.DataFrame,
    observed_leaf_scores: pd.DataFrame,
    measurement_plan: MeasurementPlan,
    seed: int | float | None = None,
) -> pd.DataFrame:
    n = len(synthetic_family_scores)
    out: dict[str, np.ndarray] = {}
    for fi, fam_name in enumerate(measurement_plan.family_names):
        leaves = measurement_plan.structural_families[fam_name].leaf_blocks
        fam_vals = synthetic_family_scores[fam_name].to_numpy(dtype=float)
        if len(leaves) == 1:
            out[leaves[0]] = fam_vals
            continue

        block_mat = np.column_stack(
            [observed_family_scores[fam_name].to_numpy(dtype=float)]
            + [observed_leaf_scores[lv].to_numpy(dtype=float) for lv in leaves]
        )
        means = np.nanmean(block_mat, axis=0)
        sigma = np.cov(block_mat, rowvar=False, ddof=1)
        sigma = stabilize_covariance_matrix(sigma)
        sig_ff = max(float(sigma[0, 0]), 1e-8)
        sig_lf = sigma[1:, [0]]
        sig_ll = sigma[1:, 1:]
        cond_mean = (fam_vals - means[0])[:, None] @ (sig_lf / sig_ff).T + means[1:]
        cond_cov = stabilize_covariance_matrix(sig_ll - (sig_lf @ sig_lf.T) / sig_ff)
        upper = np.linalg.cholesky(cond_cov).T
        z = make_rng(seed, offset=fi + 1).standard_normal((n, len(leaves)))
        leaf_mat = cond_mean + z @ upper
        for j, lv in enumerate(leaves):
            out[lv] = leaf_mat[:, j]
    return pd.DataFrame(out, index=synthetic_family_scores.index)


def _match_two_item_donors_by_rank(
    target_scores: np.ndarray,
    observed_scores: np.ndarray,
    valid_observed: np.ndarray,
    seed: int | float | None = None,
) -> np.ndarray:
    n_target = len(target_scores)
    if n_target == 0:
        return np.array([], dtype=int)
    rng = make_rng(seed)
    obs_vals = observed_scores[valid_observed].copy()
    obs_vals[~np.isfinite(obs_vals)] = 0.0
    tgt_vals = target_scores.copy()
    tgt_vals[~np.isfinite(tgt_vals)] = 0.0

    # Random tie-breaking order matching R's order(obs, runif(n))
    tie_noise = rng.random(len(valid_observed))
    obs_order = valid_observed[np.lexsort((tie_noise, obs_vals))]

    tgt_tie = rng.random(n_target)
    tgt_order = np.lexsort((tgt_tie, tgt_vals))
    ranks = np.empty(n_target, dtype=float)
    ranks[tgt_order] = np.arange(1, n_target + 1, dtype=float)
    probs = (ranks - 0.5) / float(n_target)
    donor_pos = np.clip(np.ceil(probs * len(obs_order)).astype(int), 1, len(obs_order)) - 1
    return obs_order[donor_pos]


def reconstruct_brm_items_from_leaf_scores(
    synthetic_leaf_scores: pd.DataFrame,
    observed_leaf_scores: pd.DataFrame,
    data: pd.DataFrame,
    leaf_blocks: dict[str, list[str]],
    variables: Sequence[str],
    seed: int | float | None = None,
    donor_k: int = 5,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    n_target = len(synthetic_leaf_scores)
    cols_out: dict[str, Any] = {}
    donor_rows: dict[str, np.ndarray] = {}

    for bi, (bname, bvars) in enumerate(leaf_blocks.items()):
        tgt_s = synthetic_leaf_scores[bname].to_numpy(dtype=float)
        obs_s = observed_leaf_scores[bname].to_numpy(dtype=float)
        valid_obs = np.flatnonzero(np.isfinite(obs_s))
        if valid_obs.size == 0:
            valid_obs = np.arange(len(data), dtype=int)
            obs_s = np.zeros(len(data), dtype=float)

        if len(bvars) == 2:
            donors = _match_two_item_donors_by_rank(
                tgt_s, obs_s, valid_obs, seed=derive_seed(seed, bi + 1)
            )
        else:
            rng = make_rng(seed, offset=bi + 1)
            k_eff = max(1, min(int(donor_k), len(valid_obs)))
            donors = np.empty(n_target, dtype=int)
            for i, val in enumerate(tgt_s):
                v = 0.0 if not math.isfinite(float(val)) else float(val)
                dists = np.abs(obs_s[valid_obs] - v)
                nearest = valid_obs[np.argsort(dists, kind="mergesort")[:k_eff]]
                donors[i] = int(rng.choice(nearest))

        donor_rows[bname] = donors
        for v in bvars:
            col = data[v]
            if is_categorical(col):
                cols_out[v] = pd.Categorical.from_codes(
                    col.cat.codes.to_numpy()[donors],
                    categories=col.cat.categories,
                    ordered=col.cat.ordered,
                )
            else:
                cols_out[v] = col.iloc[donors].to_numpy()

    return pd.DataFrame({v: cols_out[v] for v in variables}), donor_rows


def _fit_and_predict_bambi(
    formula: str,
    train_data: pd.DataFrame,
    pred_data: pd.DataFrame,
    family: str,
    slope_priors: dict[str, dict[str, float]],
    intercept_prior: dict[str, float] | None,
    chains: int,
    cores: int | Literal["auto"],
    iter_n: int,
    warmup: int,
    algorithm: str,
    seed: int | float | None,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Fit a ``bambi.Model`` and return ``(model, epred_or_pp_new, epred_train)``."""
    pm = require_optional("pymc", "brm", "brm")
    bmb = require_optional("bambi", "brm", "brm")

    bmb_priors: dict[str, Any] = {}
    if intercept_prior is not None:
        bmb_priors["Intercept"] = bmb.Prior(
            "Normal", mu=intercept_prior["mu"], sigma=intercept_prior["sigma"]
        )
    for term, spec in slope_priors.items():
        bmb_priors[term] = bmb.Prior("Normal", mu=spec["mu"], sigma=spec["sigma"])

    model = bmb.Model(formula, data=train_data, family=family, priors=bmb_priors or None)
    model.build()
    n_draws = max(1, int(iter_n) - int(warmup))
    n_cores = max(1, (os.cpu_count() or 2) - 1) if cores == "auto" else int(cores)
    rseed = derive_seed(seed, 0)

    if algorithm in ("fullrank", "meanfield") and family == "cumulative":
        warnings.warn(
            "PyMC/Bambi ADVI triggers a CoordinateValidationError for `cumulative` ordinal "
            "models in this backend version; falling back to MCMC sampling (`model.fit`) "
            "for this target.",
            UserWarning,
            stacklevel=2,
        )
        idata = model.fit(
            draws=n_draws,
            tune=int(warmup),
            chains=1,
            cores=1,
            progressbar=False,
            random_seed=rseed,
        )
    elif algorithm in ("fullrank", "meanfield"):
        method = "fullrank_advi" if algorithm == "fullrank" else "advi"
        with model.backend.model:
            approx = pm.fit(
                n=max(200, int(iter_n) * 4),
                method=method,
                progressbar=False,
                random_seed=rseed,
            )
            idata = approx.sample(draws=n_draws, random_seed=rseed)
    else:
        if algorithm in ("pathfinder", "laplace", "fixed_param"):
            warnings.warn(
                f"`algorithm={algorithm!r}` is not implemented separately in the PyMC/Bambi "
                "backend; running MCMC sampling (`model.fit`) instead.",
                UserWarning,
                stacklevel=2,
            )
        idata = model.fit(
            draws=n_draws,
            tune=int(warmup),
            chains=int(chains),
            cores=n_cores,
            progressbar=False,
            random_seed=rseed,
        )

    target = formula.split("~", 1)[0].strip()
    if family == "gaussian":
        idata_new = model.predict(idata, data=pred_data, kind="response_params", inplace=False)
        epred_new = np.asarray(idata_new.posterior["mu"].values, dtype=float)
        epred_new = epred_new.reshape(-1, epred_new.shape[-1])
        idata_tr = model.predict(idata, data=train_data, kind="response_params", inplace=False)
        epred_train = np.asarray(idata_tr.posterior["mu"].values, dtype=float)
        epred_train = epred_train.reshape(-1, epred_train.shape[-1])
        return model, epred_new, epred_train

    idata_pp = model.predict(idata, data=pred_data, kind="response", inplace=False)
    pp = np.asarray(idata_pp.posterior_predictive[target].values, dtype=float)
    pp = pp.reshape(-1, pp.shape[-1])
    return model, pp, pp


def _engine_brm_block_score(
    data: pd.DataFrame,
    variables: list[str],
    covariates: list[str] | None,
    measurement_plan: MeasurementPlan,
    between_block_shrink: float,
    predictor_method: str,
    predictor_k: int,
    replace: bool,
    n_aug: int,
    effective_n_aug: int,
    base_sd: float,
    sd_scale: float,
    k: float,
    chains: int,
    cores: int | Literal["auto"],
    iter_n: int,
    warmup: int,
    algorithm: str,
    seed: int | float | None,
) -> EngineResult:
    leaf_scores = make_measurement_leaf_score_frame(data, measurement_plan)
    family_scores = make_measurement_structural_score_frame(data, measurement_plan)
    score_col_map = make_brm_score_column_map(measurement_plan.family_names)

    score_data = family_scores.rename(columns=score_col_map)
    if covariates:
        model_data = pd.concat([score_data.reset_index(drop=True), data[covariates].reset_index(drop=True)], axis=1)
    else:
        model_data = score_data.reset_index(drop=True)
    score_cols = list(score_col_map.values())

    sampled_idx = make_rng(seed).choice(len(data), size=n_aug, replace=replace)
    sampled_model_data = model_data.iloc[sampled_idx].reset_index(drop=True)
    res_donors = make_brm_structural_residual_donors(
        n_obs=len(data),
        n_aug=n_aug,
        family_names=measurement_plan.family_names,
        seed=derive_seed(seed, len(measurement_plan.family_names) + 3000),
    )

    shrink_sd = float(base_sd) / ((1.0 + float(effective_n_aug) / float(len(data))) ** float(k))
    score_models: dict[str, Any] = {}
    formulas: dict[str, str] = {}
    pred_roles_meta: dict[str, Any] = {}
    prior_roles_meta: dict[str, Any] = {}
    syn_fam_cols: dict[str, np.ndarray] = {}
    inv_map = {v: k_ for k_, v in score_col_map.items()}

    for i, fam_name in enumerate(measurement_plan.family_names):
        t_col = score_col_map[fam_name]
        cands = [c for c in score_cols if c != t_col]
        between_k = min(len(cands), max(0, int(math.floor(predictor_k * between_block_shrink))))
        if between_k == 0 or not cands:
            preds: list[str] = []
        elif predictor_method == "full":
            preds = cands[:between_k]
        else:
            preds = select_predictors(
                target=t_col,
                data=score_data,
                variables=[t_col, *cands],
                predictor_method=predictor_method,
                predictor_k=between_k,
                rng=make_rng(seed, offset=i),
            )
        rhs_terms = preds + (covariates or [])
        rhs = " + ".join(rhs_terms) if rhs_terms else "1"
        formula = f"{t_col} ~ {rhs}"
        formulas[fam_name] = formula

        slope_priors, p_meta = make_brm_role_priors(
            data=model_data,
            within_block_predictors=[],
            between_block_predictors=preds,
            covariates=covariates,
            base_sd=base_sd,
            shrink_sd=shrink_sd,
            between_block_shrink=between_block_shrink,
        )
        i_prior = estimate_intercept_prior(model_data[t_col], sd_scale=sd_scale, family="gaussian")
        model, epred_new, epred_train = _fit_and_predict_bambi(
            formula=formula,
            train_data=model_data,
            pred_data=sampled_model_data,
            family="gaussian",
            slope_priors=slope_priors,
            intercept_prior=i_prior,
            chains=chains,
            cores=cores,
            iter_n=iter_n,
            warmup=warmup,
            algorithm=algorithm,
            seed=derive_seed(seed, i),
        )
        val = sample_coherent_gaussian_epred_column(
            epred_new=epred_new,
            epred_train=epred_train,
            y_train=model_data[t_col].to_numpy(dtype=float),
            template=model_data[t_col],
            donor_rows=res_donors[fam_name],
            rng=make_rng(seed, offset=len(measurement_plan.family_names) + i),
        )
        syn_fam_cols[fam_name] = val.to_numpy(dtype=float)
        score_models[fam_name] = model
        prior_roles_meta[fam_name] = p_meta
        pred_roles_meta[fam_name] = {
            "target_family": fam_name,
            "target_score": t_col,
            "between_family_predictors": [inv_map[c] for c in preds],
            "between_score_predictors": preds,
            "covariates": covariates,
            "between_k": between_k,
        }

    syn_fam_df = pd.DataFrame(syn_fam_cols)
    obs_cor_df = estimate_score_correlation(family_scores)
    tgt_cor_mat = apply_between_block_shrinkage(obs_cor_df.to_numpy(dtype=float), between_block_shrink)
    tgt_cor_df = pd.DataFrame(tgt_cor_mat, index=obs_cor_df.index, columns=obs_cor_df.columns)
    raw_cor_df = estimate_score_correlation(syn_fam_df)

    cal = calibrate_structural_score_correlations(
        score_data=syn_fam_df,
        target_cor=tgt_cor_df,
        seed=derive_seed(seed, len(measurement_plan.family_names) + 4000),
        calibration_draws=25,
    )
    syn_leaf_df = simulate_brm_leaf_scores(
        synthetic_family_scores=cal.scores,
        observed_family_scores=family_scores,
        observed_leaf_scores=leaf_scores,
        measurement_plan=measurement_plan,
        seed=derive_seed(seed, len(measurement_plan.family_names) + 1000),
    )
    synth_data, _ = reconstruct_brm_items_from_leaf_scores(
        synthetic_leaf_scores=syn_leaf_df,
        observed_leaf_scores=leaf_scores,
        data=data,
        leaf_blocks=measurement_plan.leaf_blocks,
        variables=variables,
        seed=derive_seed(seed, len(measurement_plan.family_names) + 2000),
        donor_k=5,
    )
    if covariates:
        synth_data = pd.concat(
            [synth_data.reset_index(drop=True), data.iloc[sampled_idx][covariates].reset_index(drop=True)],
            axis=1,
        )

    return EngineResult(
        models={
            "all": {
                "measurement_mode": "block_score_donor_brm",
                "measurement_blocks": measurement_plan.leaf_blocks,
                "leaf_blocks": measurement_plan.leaf_blocks,
                "structural_families": measurement_plan.structural_families,
                "block_score_models": score_models,
                "formulas": formulas,
                "predictor_roles": pred_roles_meta,
                "prior_roles": prior_roles_meta,
                "score_columns": score_col_map,
                "donor_settings": {
                    "method": "nearest_leaf_score",
                    "two_item_method": "rank_quantile_leaf_score",
                    "donor_k": 5,
                    "item_reconstruction": "copy_full_leaf_block",
                },
                "residual_donor_mode": "independent_by_structural_family",
                "score_calibration_mode": "iman_conover_rank_target",
                "score_calibration_draws": cal.draws,
                "score_calibration_selected_draw": cal.selected_draw,
                "structural_correlation_observed": obs_cor_df,
                "structural_correlation_target": tgt_cor_df,
                "structural_correlation_generated_raw": raw_cor_df,
                "structural_correlation_generated": cal.correlation,
                "structural_correlation_error_raw": cal.raw_error,
                "structural_correlation_error_calibrated": cal.error,
                "structural_correlation_max_error_raw": cal.raw_max_error,
                "structural_correlation_max_error_calibrated": cal.max_error,
                "ignored_composites": measurement_plan.ignored_composites,
                "between_block_shrink": between_block_shrink,
                "predictor_k": predictor_k,
            }
        },
        data=synth_data,
    )


def engine_brm(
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
    families: Mapping[str, Any] | None = None,
    base_sd: float = 10.0,
    sd_scale: float = 2.0,
    k: float = 2.0,
    chains: int = 2,
    cores: int | Literal["auto"] = "auto",
    iter: int = 500,  # noqa: A002
    warmup: int | None = None,
    thin: int = 2,
    algorithm: str = "fullrank",
    backend: str = "pymc",
    measurement_blocks: Mapping[str, Any] | None = None,
    between_block_shrink: float | None = None,
    effective_n_aug: int | None = None,
    seed: int | float | None = None,
) -> EngineResult:
    """Generate synthetic data using Bayesian regression models (``bambi`` + ``pymc``)."""
    del thin, backend
    require_optional("pymc", "brm", "brm")
    require_optional("bambi", "brm", "brm")

    if n_aug is None:
        n_aug = len(data)
    n_aug = int(n_aug)
    eff_n_aug = n_aug if effective_n_aug is None else int(effective_n_aug)
    eff_warmup = int(math.floor(iter / 2)) if warmup is None else int(warmup)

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

    if measurement_blocks is not None:
        m_plan = make_brm_measurement_plan(measurement_blocks, var_list)
        assert m_plan is not None
        if between_block_shrink is None:
            between_block_shrink = 0.5
        if not (0.0 <= float(between_block_shrink) <= 1.0):
            raise ValueError("`between_block_shrink` must be a single numeric value in [0, 1].")
        n_score_preds = max(len(m_plan.family_names) - 1, 0)
        if predictor_k is None:
            predictor_k = 0 if n_score_preds == 0 else max(1, round(n_score_preds / 3))
        predictor_k = min(int(predictor_k), n_score_preds)
        return _engine_brm_block_score(
            data=data,
            variables=var_list,
            covariates=cov_list,
            measurement_plan=m_plan,
            between_block_shrink=float(between_block_shrink),
            predictor_method=predictor_method,
            predictor_k=predictor_k,
            replace=replace,
            n_aug=n_aug,
            effective_n_aug=eff_n_aug,
            base_sd=base_sd,
            sd_scale=sd_scale,
            k=k,
            chains=chains,
            cores=cores,
            iter_n=iter,
            warmup=eff_warmup,
            algorithm=algorithm,
            seed=seed,
        )

    warnings.warn(
        "`engine='brm'` is running without `measurement_blocks`; "
        "psychometric block-score protection is not active.",
        UserWarning,
        stacklevel=2,
    )
    if predictor_k is None:
        predictor_k = max(1, round((len(var_list) - 1) / 3))
    predictor_k = min(int(predictor_k), max(len(var_list) - 1, 0))

    samp_rng = make_rng(seed)
    sampled_idx = samp_rng.choice(len(data), size=n_aug, replace=replace)
    sampled_data = data.iloc[sampled_idx].reset_index(drop=True)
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

    var_families = assign_families(data, variables=var_list, manual_families=families)
    b_shrink = estimate_shrinkage_prior(
        n_obs=len(data), n_syn=eff_n_aug, base_sd=base_sd, k=k
    )

    models_out: dict[str, Any] = {}
    synth_cols: dict[str, pd.Series] = {}

    for i, v in enumerate(var_list):
        preds = select_predictors(
            target=v,
            data=data,
            variables=var_list,
            predictor_method=predictor_method,
            predictor_k=predictor_k,
            rng=make_rng(seed, offset=i),
        )
        rhs_terms = preds + (cov_list or [])
        rhs = " + ".join(rhs_terms) if rhs_terms else "1"
        formula = f"{v} ~ {rhs}"
        fam = str(var_families[v])
        i_prior = estimate_intercept_prior(data[v], sd_scale=sd_scale, family=fam)
        slope_priors = {t: b_shrink for t in rhs_terms if _is_prior_safe_term(data, t)}
        if len(slope_priors) < len(rhs_terms):
            slope_priors = {"common": b_shrink}

        # Bambi's `cumulative` family requires an ordered Categorical response.
        fit_train = data
        cum_categories: list[Any] | None = None
        if fam == "cumulative" and not is_ordered_categorical(data[v]):
            fit_train = data.copy()
            cum_categories = sorted(data[v].dropna().unique().tolist())
            fit_train[v] = pd.Categorical(
                data[v], categories=cum_categories, ordered=True
            )

        model, mat_new, mat_train = _fit_and_predict_bambi(
            formula=formula,
            train_data=fit_train,
            pred_data=feeder_data,
            family=fam,
            slope_priors=slope_priors,
            intercept_prior=i_prior,
            chains=chains,
            cores=cores,
            iter_n=iter,
            warmup=eff_warmup,
            algorithm=algorithm,
            seed=derive_seed(seed, i),
        )
        draw_rng = make_rng(seed, offset=len(var_list) + i)
        if fam == "gaussian" and is_supported_numeric(data[v]):
            col_s = sample_coherent_gaussian_epred_column(
                epred_new=mat_new,
                epred_train=mat_train,
                y_train=data[v].to_numpy(dtype=float),
                template=data[v],
                donor_rows=sampled_idx,
                rng=draw_rng,
            )
        else:
            rows = draw_rng.integers(0, mat_new.shape[0], size=mat_new.shape[1])
            vec = mat_new[rows, np.arange(mat_new.shape[1])]
            # Bambi returns 0-based category codes for bernoulli/categorical/cumulative.
            if fam in ("bernoulli", "categorical", "cumulative"):
                if is_categorical(data[v]):
                    cats = data[v].cat.categories
                    idx = np.clip(np.round(vec).astype(int), 0, len(cats) - 1)
                    col_s = pd.Series(
                        pd.Categorical.from_codes(
                            idx, categories=cats, ordered=is_ordered_categorical(data[v])
                        ),
                        name=v,
                    )
                elif cum_categories is not None:
                    idx = np.clip(np.round(vec).astype(int), 0, len(cum_categories) - 1)
                    mapped = np.asarray(cum_categories)[idx]
                    col_s = reconstruct_column(mapped, data[v])
                else:
                    col_s = reconstruct_column(vec + 1.0, data[v])
            else:
                col_s = reconstruct_column(vec, data[v])

        synth_cols[v] = col_s.reset_index(drop=True)
        models_out[v] = model

    synth_df = pd.DataFrame({v: synth_cols[v] for v in var_list})
    if cov_list is not None:
        synth_df = pd.concat(
            [synth_df, feeder_data.loc[:, cov_list].reset_index(drop=True)], axis=1
        )
    return EngineResult(models=models_out, data=synth_df)
