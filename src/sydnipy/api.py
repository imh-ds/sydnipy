"""Unified ``sydni()`` orchestrator."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ._rng import make_rng
from .calibration import (
    calibrate_measurement_structural_bundles,
    estimate_score_correlation,
)
from .engines.copula import engine_copula
from .measurement import (
    apply_between_block_shrinkage,
    make_measurement_score_plan,
    make_measurement_structural_score_frame,
)
from .noise import NoiseMethod
from .retention import compute_retention_candidate_n, resolve_between_block_shrink
from .validation import (
    resolve_sydni_columns,
    validate_engine_control,
    validate_sydni_data,
    values_match,
)

EngineName = Literal["copula", "graphical", "factor", "bart", "brm"]
PredictorMethod = Literal["random_information", "random", "information", "full"]
AlgorithmName = Literal["fullrank", "meanfield", "sampling", "pathfinder", "laplace", "fixed_param"]

_VALID_ENGINES = ("brm", "copula", "bart", "factor", "graphical")
_VALID_NOISE_METHODS = ("truncnormal", "gaussian", "discrete", "random")
_VALID_PREDICTOR_METHODS = ("random_information", "random", "information", "full")


@dataclass
class SydniResult:
    """Output returned by ``sydni()``."""

    models: dict[str, Any]
    data: pd.DataFrame
    meta: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        if key == "models":
            return self.models
        if key == "data":
            return self.data
        if key == "meta":
            return self.meta
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(("models", "data", "meta"))

    def keys(self) -> list[str]:
        return ["models", "data", "meta"]


def _dispatch_engine(engine: str, **kwargs: Any) -> Any:
    if engine == "copula":
        return engine_copula(**kwargs)
    if engine == "graphical":
        from .engines.graphical import engine_graphical

        return engine_graphical(**kwargs)
    if engine == "factor":
        from .engines.factor import engine_factor

        return engine_factor(**kwargs)
    if engine == "bart":
        from .engines.bart import engine_bart

        return engine_bart(**kwargs)
    if engine == "brm":
        from .engines.brm import engine_brm

        return engine_brm(**kwargs)
    raise ValueError(f"`engine` must be one of {_VALID_ENGINES}, got {engine!r}.")


def sydni(
    data: pd.DataFrame,
    variables: Sequence[str] | None = None,
    covariates: Sequence[str] | None = None,
    engine: EngineName = "brm",
    noise_method: NoiseMethod = "truncnormal",
    c: float | Literal["auto"] = "auto",
    round_int: bool = True,
    p: float = 0.5,
    f: float = 0.5,
    r: float = 1.0,
    noise_bounds: tuple[float, float] | Sequence[float] | None = None,
    predictor_method: PredictorMethod = "random_information",
    predictor_k: int | None = None,
    replace: bool = True,
    n_aug: int | float | None = None,
    prop_aug: float | None = None,
    retain_by: str | None = None,
    retain_value: Any = None,
    balance_by: str | None = None,
    balance_value: Any = None,
    balance_target: str = "largest_group",
    families: Mapping[str, Any] | None = None,
    base_sd: float = 10.0,
    sd_scale: float = 2.0,
    k: float = 2.0,
    chains: int = 2,
    cores: int | Literal["auto"] = "auto",
    iter: int = 500,  # noqa: A002 - parity with R API
    warmup: int | None = None,
    thin: int = 2,
    algorithm: AlgorithmName = "fullrank",
    backend: str = "pymc",
    engine_control: Mapping[str, Any] | None = None,
    measurement_blocks: Mapping[str, Any] | None = None,
    between_block_shrink: float | Literal["auto"] | None = None,
    seed: int | float | None = None,
) -> SydniResult:
    """Generate perturbed synthetic datasets for robustness and sensitivity checks.

    Python port of ``sydni::sydni()`` (v0.2.0, commit ``7af49f4``).
    """
    if engine not in _VALID_ENGINES:
        raise ValueError(f"`engine` must be one of {_VALID_ENGINES}, got {engine!r}.")
    if noise_method not in _VALID_NOISE_METHODS:
        raise ValueError(
            f"`noise_method` must be one of {_VALID_NOISE_METHODS}, got {noise_method!r}."
        )
    if predictor_method not in _VALID_PREDICTOR_METHODS:
        raise ValueError(
            f"`predictor_method` must be one of {_VALID_PREDICTOR_METHODS}, "
            f"got {predictor_method!r}."
        )

    eff_warmup = int(math.floor(iter / 2)) if warmup is None else int(warmup)
    ctrl = validate_engine_control(engine_control)

    var_list, cov_list = resolve_sydni_columns(data, variables=variables, covariates=covariates)
    validate_sydni_data(data, variables=var_list, covariates=cov_list)

    retention_mode = "none"
    eff_retain_by = retain_by
    eff_retain_value = retain_value

    if balance_by is not None:
        if retain_by is not None or retain_value is not None:
            raise ValueError(
                "Use either `retain_by`/`retain_value` or `balance_by`/`balance_value`, not both."
            )
        if n_aug is not None or prop_aug is not None:
            raise ValueError(
                "Do not supply `n_aug` or `prop_aug` when `balance_by` is used; "
                "the required augmentation is calculated automatically."
            )
        if balance_target != "largest_group":
            raise ValueError("`balance_target` currently supports only 'largest_group'.")
        if not isinstance(balance_by, str) or cov_list is None or balance_by not in cov_list:
            raise ValueError("`balance_by` must name one column supplied in `covariates`.")
        if balance_value is None:
            raise ValueError("`balance_value` must be a single target-group value.")

        group_counts = data[balance_by].value_counts(dropna=False)
        target_n_obs = int(values_match(data[balance_by], balance_value).sum())
        if target_n_obs == 0:
            raise ValueError("`balance_value` was not observed in `balance_by`.")
        n_aug_int = int(group_counts.max()) - target_n_obs
        if n_aug_int < 1:
            raise ValueError(
                "The requested balance group is already tied for the largest observed group."
            )
        n_aug = n_aug_int
        eff_retain_by = balance_by
        eff_retain_value = balance_value
        retention_mode = "balance_largest_group"
    else:
        if (retain_by is None) != (retain_value is None):
            raise ValueError("Supply both `retain_by` and `retain_value`, or neither.")
        if retain_by is not None:
            if not isinstance(retain_by, str) or cov_list is None or retain_by not in cov_list:
                raise ValueError("`retain_by` must name one column supplied in `covariates`.")
            if isinstance(retain_value, (list, tuple, set, dict, np.ndarray, pd.Series)):
                raise ValueError("`retain_value` must be a single target-group value.")
            retention_mode = "target_group"

    if n_aug is not None and prop_aug is not None:
        raise ValueError("Specify only one of `n_aug` or `prop_aug`, not both.")

    if n_aug is None and prop_aug is None:
        n_aug = len(data)
    elif prop_aug is not None:
        if isinstance(prop_aug, bool) or not isinstance(prop_aug, (int, float, np.number)) or math.isnan(float(prop_aug)) or float(prop_aug) <= 0:
            raise ValueError("`prop_aug` must be a single numeric value greater than 0.")
        n_aug = round(len(data) * float(prop_aug))

    if isinstance(n_aug, bool) or not isinstance(n_aug, (int, float, np.number)) or math.isnan(float(n_aug)) or float(n_aug) < 1:
        raise ValueError("`n_aug` must be a single numeric value greater than or equal to 1.")

    if float(n_aug) % 1 != 0:
        rounded = int(round(float(n_aug)))
        warnings.warn(
            f"`n_aug` is not an integer; rounding to the nearest whole number: {rounded}.",
            UserWarning,
            stacklevel=2,
        )
        n_aug = rounded
    else:
        n_aug = int(n_aug)

    shrink_val, shrink_source = resolve_between_block_shrink(
        between_block_shrink=between_block_shrink,
        n_obs=len(data),
        n_retained=n_aug,
        auto_when_null=(measurement_blocks is not None) or (retention_mode != "none"),
    )

    eff_measurement_blocks: Mapping[str, Any] | None = measurement_blocks
    if measurement_blocks is None:
        measurement_blocks_source = "none"
    else:
        measurement_blocks_source = "user_supplied"
    if eff_measurement_blocks is None and shrink_val is not None:
        eff_measurement_blocks = {v: [v] for v in var_list}
        measurement_blocks_source = "implicit_singletons"

    engine_measurement_blocks = (
        None if (engine == "copula" and measurement_blocks is None) else eff_measurement_blocks
    )

    candidate_n = n_aug
    retention_prevalence: float | None = None
    if retention_mode != "none":
        assert eff_retain_by is not None
        retention_prevalence = float(values_match(data[eff_retain_by], eff_retain_value).mean())
        if not math.isfinite(retention_prevalence) or retention_prevalence <= 0.0:
            raise ValueError("The requested retained group was not observed in `retain_by`.")
        candidate_n = compute_retention_candidate_n(n_retained=n_aug, prevalence=retention_prevalence)

    if candidate_n > len(data) and not replace:
        warnings.warn(
            "`replace` cannot be False when `n_aug` exceeds the number of observed rows. "
            "Setting `replace = True`.",
            UserWarning,
            stacklevel=2,
        )
        replace = True

    if predictor_k is not None:
        if isinstance(predictor_k, bool) or not isinstance(predictor_k, (int, float, np.number)) or math.isnan(float(predictor_k)) or float(predictor_k) < 0:
            raise ValueError("`predictor_k` must be a single non-negative number.")
        predictor_k = min(int(round(float(predictor_k))), max(len(var_list) - 1, 0))

    selected_cols = var_list + (cov_list or [])
    work_data = data.loc[:, selected_cols].copy()

    meta: dict[str, Any] = {
        "variables": var_list,
        "covariates": cov_list,
        "engine": engine,
        "noise_method": noise_method,
        "c": c,
        "round_int": round_int,
        "p": p,
        "f": f,
        "r": r,
        "noise_bounds": noise_bounds,
        "predictor_method": predictor_method,
        "predictor_k": predictor_k,
        "replace": replace,
        "n_aug": n_aug,
        "candidate_n": candidate_n,
        "prop_aug": prop_aug,
        "retention_mode": retention_mode,
        "retain_by": eff_retain_by,
        "retain_value": eff_retain_value,
        "balance_by": balance_by,
        "balance_value": balance_value,
        "balance_target": None if balance_by is None else balance_target,
        "retention_prevalence_observed": retention_prevalence,
        "effective_augmentation_ratio": n_aug / float(len(work_data)),
        "families": families,
        "base_sd": base_sd,
        "sd_scale": sd_scale,
        "k": k,
        "chains": chains,
        "cores": cores,
        "iter": iter,
        "warmup": eff_warmup,
        "thin": thin,
        "algorithm": algorithm,
        "backend": backend,
        "engine_control": ctrl,
        "measurement_blocks": eff_measurement_blocks,
        "measurement_blocks_source": measurement_blocks_source,
        "between_block_shrink_requested": between_block_shrink,
        "between_block_shrink": shrink_val,
        "shrinkage_source": shrink_source,
        "shrinkage_formula": (
            "1 / (1 + n_retained / n_obs)"
            if shrink_source == "auto_effective_augmentation"
            else None
        ),
        "seed": seed,
        "input_summary": {
            "n_obs": len(work_data),
            "n_variables": len(var_list),
            "n_covariates": len(cov_list or []),
            "column_names": list(work_data.columns),
        },
    }

    if engine == "copula":
        synth = _dispatch_engine(
            "copula",
            data=work_data,
            variables=var_list,
            covariates=cov_list,
            noise_method=noise_method,
            noise_bounds=noise_bounds,
            c=c,
            p=p,
            f=f,
            r=r,
            round_int=round_int,
            n_aug=candidate_n,
            effective_n_aug=n_aug,
            engine_control=ctrl,
            measurement_blocks=engine_measurement_blocks,
            between_block_shrink=shrink_val,
            seed=seed,
        )
    elif engine == "brm":
        synth = _dispatch_engine(
            "brm",
            data=work_data,
            variables=var_list,
            covariates=cov_list,
            noise_method=noise_method,
            noise_bounds=noise_bounds,
            c=c,
            p=p,
            r=r,
            f=f,
            round_int=round_int,
            predictor_method=predictor_method,
            predictor_k=predictor_k,
            replace=replace,
            n_aug=candidate_n,
            effective_n_aug=n_aug,
            families=families,
            base_sd=base_sd,
            sd_scale=sd_scale,
            k=k,
            chains=chains,
            cores=cores,
            iter=iter,
            warmup=eff_warmup,
            thin=thin,
            algorithm=algorithm,
            seed=seed,
            backend=backend,
            measurement_blocks=engine_measurement_blocks,
            between_block_shrink=shrink_val,
        )
    elif engine == "bart":
        synth = _dispatch_engine(
            "bart",
            data=work_data,
            variables=var_list,
            covariates=cov_list,
            noise_method=noise_method,
            noise_bounds=noise_bounds,
            c=c,
            p=p,
            f=f,
            r=r,
            round_int=round_int,
            predictor_method=predictor_method,
            predictor_k=predictor_k,
            replace=replace,
            n_aug=candidate_n,
            effective_n_aug=n_aug,
            k=k,
            engine_control=ctrl,
            measurement_blocks=engine_measurement_blocks,
            between_block_shrink=shrink_val,
            seed=seed,
        )
    else:  # factor | graphical
        synth = _dispatch_engine(
            engine,
            data=work_data,
            variables=var_list,
            covariates=cov_list,
            noise_method=noise_method,
            noise_bounds=noise_bounds,
            c=c,
            p=p,
            f=f,
            r=r,
            round_int=round_int,
            n_aug=candidate_n,
            effective_n_aug=n_aug,
            k=k,
            engine_control=ctrl,
            measurement_blocks=engine_measurement_blocks,
            between_block_shrink=shrink_val,
            seed=seed,
        )

    models: dict[str, Any] = dict(synth["models"])
    synth_data: pd.DataFrame = synth["data"]

    if retention_mode != "none":
        assert eff_retain_by is not None and shrink_val is not None
        eligible = np.flatnonzero(values_match(synth_data[eff_retain_by], eff_retain_value))
        if len(eligible) < n_aug:
            raise RuntimeError(
                f"Only {len(eligible)} eligible synthetic rows were generated, but {n_aug} were "
                "requested. Re-run with a different seed or a more common retained group."
            )
        rng_ret = make_rng(seed, offset=9000)
        retained_indices = rng_ret.choice(eligible, size=n_aug, replace=False)
        retained_raw = synth_data.iloc[retained_indices].reset_index(drop=True)

        m_plan = make_measurement_score_plan(eff_measurement_blocks, var_list)
        assert m_plan is not None
        obs_scores = make_measurement_structural_score_frame(work_data, m_plan)
        obs_cor_df = estimate_score_correlation(obs_scores)
        tgt_cor_mat = apply_between_block_shrinkage(obs_cor_df.to_numpy(dtype=float), shrink_val)
        tgt_cor_df = pd.DataFrame(tgt_cor_mat, index=obs_cor_df.index, columns=obs_cor_df.columns)

        cal_seed = None if seed is None or not math.isfinite(float(seed)) else float(seed) + 10000
        bundle = calibrate_measurement_structural_bundles(
            data=retained_raw,
            measurement_plan=m_plan,
            target_cor=tgt_cor_df,
            seed=cal_seed,
            calibration_draws=25,
        )
        diag = bundle.diagnostics
        synth_data = bundle.data
        meta["eligible_candidate_n"] = int(len(eligible))
        meta["retained_n"] = n_aug
        meta["post_retention_calibration"] = True

        retention_meta: dict[str, Any] = {
            "retention_mode": retention_mode,
            "retain_by": eff_retain_by,
            "retain_value": eff_retain_value,
            "candidate_n": candidate_n,
            "eligible_candidate_n": int(len(eligible)),
            "retained_n": n_aug,
            "effective_augmentation_ratio": n_aug / float(len(work_data)),
            "between_block_shrink": shrink_val,
            "shrinkage_source": shrink_source,
            "post_retention_calibration": True,
            "structural_correlation_observed": obs_cor_df,
            "structural_correlation_target": tgt_cor_df,
            "structural_correlation_generated_raw": diag["correlation_raw"],
            "structural_correlation_generated": diag["correlation"],
            "structural_correlation_error_raw": diag["error_raw"],
            "structural_correlation_error_calibrated": diag["error"],
            "structural_correlation_max_error_raw": diag["max_error_raw"],
            "structural_correlation_max_error_calibrated": diag["max_error"],
            "score_calibration_mode": "iman_conover_family_bundle_post_retention",
        }
        if "all" in models:
            models["all"] = {**models["all"], **retention_meta}
        else:
            models["all"] = retention_meta

    return SydniResult(models=models, data=synth_data, meta=meta)
