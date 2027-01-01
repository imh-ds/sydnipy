"""Iman–Conover structural score and complete-family bundle calibration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._rng import make_rng
from .measurement import MeasurementPlan, make_measurement_structural_score_frame
from .stats import (
    coerce_structural_input,
    pairwise_cor,
    stabilize_correlation_matrix,
)


def estimate_score_correlation(score_data: pd.DataFrame) -> pd.DataFrame:
    """Compute a stabilized correlation matrix over structural score columns."""
    cols = list(score_data.columns)
    p = len(cols)
    if p == 0:
        return pd.DataFrame()
    if p == 1:
        return pd.DataFrame(np.ones((1, 1), dtype=float), index=cols, columns=cols)

    cor_mat = pairwise_cor(score_data.to_numpy(dtype=float))
    cor_mat[~np.isfinite(cor_mat)] = 0.0
    cor_mat = 0.5 * (cor_mat + cor_mat.T)
    np.fill_diagonal(cor_mat, 1.0)
    cor_mat = stabilize_correlation_matrix(cor_mat)
    return pd.DataFrame(cor_mat, index=cols, columns=cols)


def _summarize_correlation_error(
    cor_mat: pd.DataFrame, target_cor: pd.DataFrame
) -> tuple[float, float]:
    aligned = cor_mat.loc[target_cor.index, target_cor.columns].to_numpy(dtype=float)
    tgt = target_cor.to_numpy(dtype=float)
    err = np.abs(aligned - tgt)
    err[~np.isfinite(err)] = 0.0
    np.fill_diagonal(err, 0.0)
    off = err[~np.eye(err.shape[0], dtype=bool)]
    if off.size == 0:
        return 0.0, 0.0
    return float(np.mean(off)), float(np.max(off))


def _iman_conover_once(
    score_data: pd.DataFrame,
    target_cor: pd.DataFrame,
    seed: int | float | None = None,
) -> pd.DataFrame:
    cols = list(score_data.columns)
    n, p = score_data.shape
    rng = make_rng(seed)

    latent = rng.standard_normal((n, p))
    # Column-wise standardization (ddof=1)
    means = latent.mean(axis=0)
    sds = latent.std(axis=0, ddof=1)
    sds = np.where(sds == 0.0, 1.0, sds)
    latent = (latent - means) / sds
    latent[~np.isfinite(latent)] = 0.0

    latent_cor = pairwise_cor(latent)
    latent_cor[~np.isfinite(latent_cor)] = 0.0
    latent_cor = stabilize_correlation_matrix(latent_cor)

    # Upper triangular Cholesky matching R's chol()
    latent_chol = np.linalg.cholesky(latent_cor).T
    target_chol = np.linalg.cholesky(target_cor.loc[cols, cols].to_numpy(dtype=float)).T
    transform = np.linalg.solve(latent_chol, target_chol)
    latent_target = latent @ transform

    out_cols: dict[str, np.ndarray] = {}
    for j, col in enumerate(cols):
        # Stable tie-breaking by row index matching R's order(x, seq_len(n))
        target_order = np.argsort(latent_target[:, j], kind="mergesort")
        values = np.sort(score_data[col].to_numpy(dtype=float))
        calibrated = np.empty(n, dtype=float)
        calibrated[target_order] = values
        out_cols[col] = calibrated
    return pd.DataFrame(out_cols, index=score_data.index)


@dataclass
class ScoreCalibrationResult:
    scores: pd.DataFrame
    correlation: pd.DataFrame
    error: float
    max_error: float
    raw_error: float
    raw_max_error: float
    draws: int
    selected_draw: int | None


def calibrate_structural_score_correlations(
    score_data: pd.DataFrame,
    target_cor: pd.DataFrame,
    seed: int | float | None = None,
    calibration_draws: int = 25,
) -> ScoreCalibrationResult:
    """Iman–Conover rank calibration of structural score columns toward ``target_cor``."""
    cols = list(score_data.columns)
    n, p = score_data.shape
    draws = max(1, int(calibration_draws))

    tgt_mat = stabilize_correlation_matrix(target_cor.loc[cols, cols].to_numpy(dtype=float))
    tgt = pd.DataFrame(tgt_mat, index=cols, columns=cols)
    raw_cor = estimate_score_correlation(score_data)
    raw_mean, raw_max = _summarize_correlation_error(raw_cor, tgt)

    if p < 2 or n < 3:
        return ScoreCalibrationResult(
            scores=score_data.copy(),
            correlation=raw_cor,
            error=raw_mean,
            max_error=raw_max,
            raw_error=raw_mean,
            raw_max_error=raw_max,
            draws=draws,
            selected_draw=None,
        )

    best_df: pd.DataFrame | None = None
    best_cor: pd.DataFrame | None = None
    best_mean = math.inf
    best_max = math.inf
    best_draw = 1

    for draw in range(1, draws + 1):
        draw_seed = None if seed is None or not math.isfinite(float(seed)) else float(seed) + draw - 1
        cand = _iman_conover_once(score_data, tgt, seed=draw_seed)
        cand_cor = estimate_score_correlation(cand)
        c_mean, c_max = _summarize_correlation_error(cand_cor, tgt)
        if best_df is None or c_max < best_max or (
            math.isclose(c_max, best_max, abs_tol=1e-12) and c_mean < best_mean
        ):
            best_df = cand
            best_cor = cand_cor
            best_mean = c_mean
            best_max = c_max
            best_draw = draw

    assert best_df is not None and best_cor is not None
    return ScoreCalibrationResult(
        scores=best_df,
        correlation=best_cor,
        error=best_mean,
        max_error=best_max,
        raw_error=raw_mean,
        raw_max_error=raw_max,
        draws=draws,
        selected_draw=best_draw,
    )


def _make_score_permutation(source_scores: np.ndarray, target_scores: np.ndarray) -> np.ndarray:
    n = len(source_scores)
    if n == 0:
        return np.array([], dtype=int)
    src = np.asarray(source_scores, dtype=float).copy()
    tgt = np.asarray(target_scores, dtype=float).copy()
    src[~np.isfinite(src)] = 0.0
    tgt[~np.isfinite(tgt)] = 0.0
    src_order = np.argsort(src, kind="mergesort")
    tgt_order = np.argsort(tgt, kind="mergesort")
    perm = np.empty(n, dtype=int)
    perm[tgt_order] = src_order
    return perm


def _apply_bundle_permutation(
    data: pd.DataFrame,
    source_scores: pd.DataFrame,
    target_scores: pd.DataFrame,
    measurement_plan: MeasurementPlan,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    out = data.copy()
    perms: dict[str, np.ndarray] = {}
    for fam_name in measurement_plan.family_names:
        fam_vars = measurement_plan.structural_families[fam_name].variables
        perm = _make_score_permutation(
            source_scores[fam_name].to_numpy(dtype=float),
            target_scores[fam_name].to_numpy(dtype=float),
        )
        for v in fam_vars:
            col = data[v]
            out[v] = col.iloc[perm].to_numpy() if not isinstance(col.dtype, pd.CategoricalDtype) else pd.Categorical.from_codes(
                col.cat.codes.to_numpy()[perm],
                categories=col.cat.categories,
                ordered=col.cat.ordered,
            )
        perms[fam_name] = perm
    return out, perms


def estimate_within_family_correlation_change(
    before: pd.DataFrame,
    after: pd.DataFrame,
    measurement_plan: MeasurementPlan,
) -> tuple[dict[str, float], float]:
    by_family: dict[str, float] = {}
    for fam_name in measurement_plan.family_names:
        fam_vars = measurement_plan.structural_families[fam_name].variables
        if len(fam_vars) < 2:
            by_family[fam_name] = 0.0
            continue
        b_mat = np.column_stack([coerce_structural_input(before[v]) for v in fam_vars])
        a_mat = np.column_stack([coerce_structural_input(after[v]) for v in fam_vars])
        diff = np.abs(pairwise_cor(b_mat) - pairwise_cor(a_mat))
        finite = diff[np.isfinite(diff)]
        by_family[fam_name] = float(np.max(finite)) if finite.size > 0 else 0.0
    max_change = max(by_family.values()) if by_family else 0.0
    return by_family, max_change


def estimate_score_covariate_correlations(
    score_data: pd.DataFrame,
    data: pd.DataFrame,
    covariates: Sequence[str],
) -> pd.DataFrame:
    score_cols = list(score_data.columns)
    if not covariates:
        return pd.DataFrame(index=score_cols, columns=[], dtype=float)
    cov_frame = data.loc[:, list(covariates)].copy()
    try:
        encoded = pd.get_dummies(cov_frame, drop_first=False, dtype=float)
        cov_mat = encoded.to_numpy(dtype=float)
        cov_names = list(encoded.columns)
    except Exception:
        return pd.DataFrame(index=score_cols, columns=[], dtype=float)
    if cov_mat.shape[0] != len(score_data) or cov_mat.shape[1] == 0:
        return pd.DataFrame(index=score_cols, columns=[], dtype=float)
    combined = np.column_stack([score_data.to_numpy(dtype=float), cov_mat])
    cor = pairwise_cor(combined)
    p_s = len(score_cols)
    return pd.DataFrame(cor[:p_s, p_s:], index=score_cols, columns=cov_names)


@dataclass
class BundleCalibrationResult:
    data: pd.DataFrame
    diagnostics: dict[str, Any]


def calibrate_measurement_structural_bundles(
    data: pd.DataFrame,
    measurement_plan: MeasurementPlan,
    target_cor: pd.DataFrame,
    seed: int | float | None = None,
    calibration_draws: int = 25,
) -> BundleCalibrationResult:
    """Calibrate between-family score correlations via complete-family row permutations.

    Candidate 0 is the raw uncalibrated dataset, so calibration cannot worsen
    either max or mean absolute off-diagonal error.
    """
    draws = max(1, int(calibration_draws))
    fams = measurement_plan.family_names
    raw_scores = make_measurement_structural_score_frame(data, measurement_plan)
    tgt_mat = stabilize_correlation_matrix(target_cor.loc[fams, fams].to_numpy(dtype=float))
    tgt = pd.DataFrame(tgt_mat, index=fams, columns=fams)
    raw_cor = estimate_score_correlation(raw_scores)
    raw_mean, raw_max = _summarize_correlation_error(raw_cor, tgt)

    best_data = data.copy()
    best_scores = raw_scores
    best_cor = raw_cor
    best_mean = raw_mean
    best_max = raw_max
    best_draw = 0
    best_perms = {f: np.arange(len(data), dtype=int) for f in fams}
    fallback_reason: str | None = None

    if len(fams) < 2:
        fallback_reason = "fewer_than_two_structural_families"
    elif len(raw_scores) < 3:
        fallback_reason = "fewer_than_three_synthetic_rows"
    else:
        # Permuting each family's rows together leaves every item mean/SD and every
        # family's multiset of scores unchanged, so we can score candidate permutations
        # directly on `raw_scores` and permute the DataFrame once for the winner.
        raw_arr = raw_scores[fams].to_numpy(dtype=float)
        src_clean = np.where(np.isfinite(raw_arr), raw_arr, 0.0)
        src_orders = [np.argsort(src_clean[:, j], kind="mergesort") for j in range(len(fams))]
        best_cand_scores: np.ndarray | None = None
        best_target_scores: pd.DataFrame | None = None

        for draw in range(1, draws + 1):
            draw_seed = (
                None if seed is None or not math.isfinite(float(seed)) else float(seed) + draw - 1
            )
            cand_score_target = _iman_conover_once(raw_scores, tgt, seed=draw_seed)
            tgt_arr = cand_score_target[fams].to_numpy(dtype=float)
            tgt_clean = np.where(np.isfinite(tgt_arr), tgt_arr, 0.0)

            cand_arr = np.empty_like(raw_arr)
            cand_perms: dict[str, np.ndarray] = {}
            for j, fam_name in enumerate(fams):
                tgt_order = np.argsort(tgt_clean[:, j], kind="mergesort")
                perm = np.empty(len(raw_arr), dtype=int)
                perm[tgt_order] = src_orders[j]
                cand_arr[:, j] = raw_arr[perm, j]
                cand_perms[fam_name] = perm

            cand_cor = estimate_score_correlation(
                pd.DataFrame(cand_arr, index=raw_scores.index, columns=fams)
            )
            c_mean, c_max = _summarize_correlation_error(cand_cor, tgt)
            if c_max < best_max or (
                math.isclose(c_max, best_max, abs_tol=1e-12) and c_mean < best_mean
            ):
                best_cand_scores = cand_arr
                best_target_scores = cand_score_target
                best_cor = cand_cor
                best_mean = c_mean
                best_max = c_max
                best_draw = draw
                best_perms = cand_perms

        if best_draw == 0:
            fallback_reason = "raw_candidate_selected"
        elif best_target_scores is not None and best_cand_scores is not None:
            best_data, best_perms = _apply_bundle_permutation(
                data=data,
                source_scores=raw_scores,
                target_scores=best_target_scores,
                measurement_plan=measurement_plan,
            )
            best_scores = pd.DataFrame(best_cand_scores, index=raw_scores.index, columns=fams)

    within_by_fam, within_max = estimate_within_family_correlation_change(
        before=data, after=best_data, measurement_plan=measurement_plan
    )
    diagnostics = {
        "scores_raw": raw_scores,
        "scores": best_scores,
        "correlation_raw": raw_cor,
        "correlation": best_cor,
        "error_raw": raw_mean,
        "error": best_mean,
        "max_error_raw": raw_max,
        "max_error": best_max,
        "draws": draws,
        "selected_draw": best_draw,
        "fallback_reason": fallback_reason,
        "permutations": best_perms,
        "within_family_correlation_change": within_by_fam,
        "within_family_correlation_max_change": within_max,
    }
    return BundleCalibrationResult(data=best_data, diagnostics=diagnostics)
