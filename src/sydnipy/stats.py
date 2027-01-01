"""Core statistical, matrix, scaling, and marginal reconstruction utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ._rng import make_rng
from .validation import is_categorical, is_ordered_categorical, is_supported_numeric


def coerce_structural_input(s: pd.Series) -> np.ndarray:
    """Convert numeric, boolean, or categorical Series to a float64 vector.

    Categoricals map to 1-based level indices (matching R's ``as.integer(factor)``),
    with missing values mapped to ``np.nan``.
    """
    if is_categorical(s):
        codes = s.cat.codes.to_numpy(dtype=float)
        return np.where(codes < 0, np.nan, codes + 1.0)
    if pd.api.types.is_bool_dtype(s.dtype):
        return s.to_numpy(dtype=float, na_value=np.nan)
    return s.to_numpy(dtype=float, na_value=np.nan)


def make_structural_matrix(data: pd.DataFrame, variables: list[str]) -> np.ndarray:
    """Build an ``(n, p)`` float64 matrix from selected DataFrame columns."""
    cols = [coerce_structural_input(data[v]) for v in variables]
    return np.column_stack(cols) if cols else np.empty((len(data), 0), dtype=float)


def pairwise_cor(mat: np.ndarray) -> np.ndarray:
    """Compute pairwise-complete Pearson correlation matrix, matching R's ``cor()``."""
    arr = np.asarray(mat, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    p = arr.shape[1]
    if p == 0:
        return np.empty((0, 0), dtype=float)
    if p == 1:
        return np.ones((1, 1), dtype=float)

    if not np.isnan(arr).any():
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(arr, rowvar=False)
        c = np.atleast_2d(np.asarray(c, dtype=float))
        np.fill_diagonal(c, 1.0)
        return c

    c = np.full((p, p), np.nan, dtype=float)
    for i in range(p):
        c[i, i] = 1.0
        for j in range(i + 1, p):
            mask = np.isfinite(arr[:, i]) & np.isfinite(arr[:, j])
            if mask.sum() >= 2:
                xi = arr[mask, i]
                xj = arr[mask, j]
                si = np.std(xi, ddof=1)
                sj = np.std(xj, ddof=1)
                if si > 0 and sj > 0:
                    val = float(np.corrcoef(xi, xj)[0, 1])
                    c[i, j] = c[j, i] = val
    return c


def cor_shrink(mat: np.ndarray) -> np.ndarray:
    """Analytical Schäfer–Strimmer (2005) correlation matrix shrinkage toward ``I``.

    Matches ``corpcor::cor.shrink(x, verbose = FALSE)`` for unweighted data.
    """
    arr = np.asarray(mat, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n, p = arr.shape
    if p == 0:
        return np.empty((0, 0), dtype=float)
    if p == 1:
        return np.ones((1, 1), dtype=float)
    if n < 3:
        return np.eye(p, dtype=float)

    means = np.nanmean(arr, axis=0)
    stds = np.nanstd(arr, axis=0, ddof=1)
    zero_sd = ~np.isfinite(stds) | (stds == 0.0)
    safe_stds = np.where(zero_sd, 1.0, stds)

    xs = (arr - means) / safe_stds
    # Replace non-finite entries (only if any) with 0 for product matrix
    xs = np.where(np.isfinite(xs), xs, 0.0)

    # corpcor::.cor.shrink uses W_k = xs_ki * xs_kj, r = sum(W)/(n-1),
    # v_ij = n / (n - 1)^3 * sum((W_k - mean(W))^2)
    r_mat = (xs.T @ xs) / (n - 1.0)
    xs2 = xs * xs
    # sum_k (xs_ki * xs_kj)^2 = (xs^2)^T @ (xs^2)
    sum_w2 = xs2.T @ xs2
    sum_w = (n - 1.0) * r_mat
    # sum_k (w_k - mean(w))^2 = sum_k w_k^2 - (sum_k w_k)^2 / n
    centered_ss = np.maximum(0.0, sum_w2 - (sum_w * sum_w) / n)
    v_mat = (n / ((n - 1.0) ** 3)) * centered_ss

    off_diag = ~np.eye(p, dtype=bool)
    num = float(np.sum(v_mat[off_diag]))
    den = float(np.sum(r_mat[off_diag] ** 2))

    if den == 0.0 or not np.isfinite(den):
        lam = 1.0
    else:
        lam = float(np.clip(num / den, 0.0, 1.0))

    shrunk = (1.0 - lam) * r_mat
    shrunk[~np.isfinite(shrunk)] = 0.0
    # Zero out rows/cols for constant variables
    if zero_sd.any():
        shrunk[zero_sd, :] = 0.0
        shrunk[:, zero_sd] = 0.0
    np.fill_diagonal(shrunk, 1.0)
    return 0.5 * (shrunk + shrunk.T)


def shrink_cormat(
    cor_group: np.ndarray,
    cor_global: np.ndarray,
    n_group: int | float,
    shrink_const: float = 30.0,
) -> np.ndarray:
    """Blend a subgroup correlation matrix toward a global target."""
    lam = float(n_group) / (float(n_group) + float(shrink_const))
    return lam * np.asarray(cor_group, dtype=float) + (1.0 - lam) * np.asarray(
        cor_global, dtype=float
    )


def stabilize_correlation_matrix(sigma: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Project a square matrix to a symmetric PD unit-diagonal correlation matrix."""
    arr = np.asarray(sigma, dtype=float).copy()
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("`sigma` must be a square matrix.")
    p = arr.shape[0]
    if p == 0:
        return arr

    arr[~np.isfinite(arr)] = 0.0
    arr = 0.5 * (arr + arr.T)
    np.fill_diagonal(arr, 1.0)

    eigvals, eigvecs = np.linalg.eigh(arr)
    eigvals = np.maximum(eigvals, float(tol))
    sigma_pd = (eigvecs * eigvals) @ eigvecs.T
    sigma_pd = 0.5 * (sigma_pd + sigma_pd.T)

    scale = np.sqrt(np.diag(sigma_pd))
    scale = np.where(scale < tol, 1.0, scale)
    sigma_pd = sigma_pd / np.outer(scale, scale)
    np.fill_diagonal(sigma_pd, 1.0)
    return sigma_pd


def stabilize_covariance_matrix(sigma: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Project a square matrix to a symmetric PD covariance matrix."""
    arr = np.asarray(sigma, dtype=float).copy()
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("`sigma` must be a square matrix.")
    if arr.shape[0] == 0:
        return arr

    arr[~np.isfinite(arr)] = 0.0
    arr = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(arr)
    eigvals = np.maximum(eigvals, float(tol))
    out = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (out + out.T)


def cov2cor(cov: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix (R's ``cov2cor``)."""
    arr = np.asarray(cov, dtype=float)
    d = np.sqrt(np.maximum(np.diag(arr), 0.0))
    d = np.where(d == 0.0, 1.0, d)
    out = arr / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


def simulate_latent_gaussian(
    n: int, sigma: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``n`` samples from ``N(0, stabilize_correlation_matrix(sigma))``."""
    sigma_pd = stabilize_correlation_matrix(sigma)
    p = sigma_pd.shape[0]
    if n <= 0:
        return np.empty((0, p), dtype=float)
    z = rng.standard_normal((n, p))
    # R's chol(sigma) is upper triangular U such that U^T U = sigma;
    # np.linalg.cholesky gives lower L such that L L^T = sigma, so z @ L.T == z @ U.
    upper = np.linalg.cholesky(sigma_pd).T
    return z @ upper


def simulate_gaussian_copula(
    n: int, sigma: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Simulate ``n`` uniform margin draws from a Gaussian copula with correlation ``sigma``."""
    z = simulate_latent_gaussian(n, sigma, rng)
    return norm.cdf(z)


def empirical_quantile_map(u: np.ndarray, x: pd.Series) -> pd.Series:
    """Map uniform draws ``u`` through the empirical distribution of ``x``.

    - Categorical: discrete rank index into sorted observed values.
    - Integer / integer-like numeric: Hyndman–Fan type 1 (``inverted_cdf``).
    - Continuous numeric: Hyndman–Fan type 8 (``median_unbiased``).
    """
    u_arr = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    observed = x.dropna()
    if len(observed) == 0:
        raise ValueError("Cannot reconstruct empirical margins from an entirely missing column.")

    if is_categorical(x):
        sorted_codes = np.sort(observed.cat.codes.to_numpy())
        idx = np.maximum(1, np.ceil(u_arr * len(sorted_codes)).astype(int)) - 1
        idx = np.clip(idx, 0, len(sorted_codes) - 1)
        mapped_codes = sorted_codes[idx]
        cats = x.cat.categories
        return pd.Series(
            pd.Categorical.from_codes(mapped_codes, categories=cats, ordered=is_ordered_categorical(x)),
            name=x.name,
        )

    obs_num = observed.to_numpy(dtype=float)
    tol = float(np.sqrt(np.finfo(float).eps))
    is_int_like = bool(
        pd.api.types.is_integer_dtype(x.dtype)
        or (is_supported_numeric(x) and np.all(np.abs(obs_num - np.round(obs_num)) < tol))
    )

    if is_int_like:
        q = np.quantile(obs_num, u_arr, method="inverted_cdf")
        return pd.Series(np.round(q).astype(np.int64), name=x.name)

    q = np.quantile(obs_num, u_arr, method="median_unbiased")
    return pd.Series(q.astype(float), name=x.name)


def reconstruct_column(values: pd.Series | np.ndarray, template: pd.Series) -> pd.Series:
    """Reconstruct synthetic values to match ``template``'s dtype and observed range."""
    arr = values.to_numpy() if isinstance(values, pd.Series) else np.asarray(values)
    observed = template.dropna()

    if is_categorical(template):
        cats = template.cat.categories
        n_levels = len(cats)
        if isinstance(values, pd.Series) and is_categorical(values):
            return pd.Series(
                pd.Categorical(values.astype(object), categories=cats, ordered=is_ordered_categorical(template)),
                name=template.name,
            )
        num_vals = np.asarray(arr, dtype=float)
        na_mask = ~np.isfinite(num_vals)
        safe_vals = np.where(na_mask, 1.0, num_vals)
        level_idx = np.clip(np.round(safe_vals).astype(int), 1, n_levels) - 1
        level_idx[na_mask] = -1
        return pd.Series(
            pd.Categorical.from_codes(level_idx, categories=cats, ordered=is_ordered_categorical(template)),
            name=template.name,
        )

    num_vals = np.asarray(arr, dtype=float)
    obs_num = observed.to_numpy(dtype=float)
    if obs_num.size > 0:
        lo = float(np.min(obs_num))
        hi = float(np.max(obs_num))
        num_vals = np.clip(num_vals, lo, hi)

    tol = float(np.sqrt(np.finfo(float).eps))
    is_int_like = bool(
        pd.api.types.is_integer_dtype(template.dtype)
        or (obs_num.size > 0 and np.all(np.abs(obs_num - np.round(obs_num)) < tol))
    )
    if is_int_like:
        rounded = np.round(num_vals)
        if np.isnan(rounded).any():
            return pd.Series(rounded, name=template.name).astype("Int64")
        return pd.Series(rounded.astype(np.int64), name=template.name)

    return pd.Series(num_vals.astype(float), name=template.name)


def standardize_score(x: np.ndarray | pd.Series) -> np.ndarray:
    """Standardize a 1D vector (ddof=1); return zeros if constant/degenerate."""
    arr = np.asarray(x, dtype=float)
    valid = arr[np.isfinite(arr)]
    if valid.size < 2:
        return np.zeros(len(arr), dtype=float)
    sd = float(np.std(valid, ddof=1))
    eps = float(np.sqrt(np.finfo(float).eps))
    if not np.isfinite(sd) or sd <= eps:
        return np.zeros(len(arr), dtype=float)
    out = (arr - float(np.mean(valid))) / sd
    out[~np.isfinite(out)] = 0.0
    return out


def make_predictor_frame(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return predictor DataFrame or an intercept-only column when empty."""
    if not columns:
        return pd.DataFrame({"(Intercept)": np.ones(len(data), dtype=float)}, index=data.index)
    return data.loc[:, columns].copy()


def make_numeric_design_matrix(frame: pd.DataFrame) -> np.ndarray:
    """One-hot encode non-numeric columns (similar to ``model.matrix(~ . - 1)``)."""
    encoded = pd.get_dummies(frame, drop_first=False, dtype=float)
    return encoded.to_numpy(dtype=float)


def sample_coherent_gaussian_epred_column(
    epred_new: np.ndarray,
    epred_train: np.ndarray,
    y_train: np.ndarray | pd.Series,
    template: pd.Series,
    donor_rows: np.ndarray,
    epred_rows: np.ndarray | None = None,
    residual_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> pd.Series:
    """Draw coherent posterior-predictive values by adding donor empirical residuals."""
    en = np.asarray(epred_new, dtype=float)
    et = np.asarray(epred_train, dtype=float)
    if en.ndim != 2 or et.ndim != 2:
        raise ValueError("`epred_new` and `epred_train` must be 2D matrices.")
    n_draws, n_new = en.shape
    if epred_rows is None:
        gen = rng if rng is not None else make_rng(None)
        rows = gen.integers(0, n_draws, size=n_new)
    else:
        rows = np.asarray(epred_rows, dtype=int)
        if len(rows) != n_new:
            raise ValueError("`epred_rows` must have one entry per posterior expectation column.")
        if np.any(rows < 0) or np.any(rows >= n_draws):
            raise ValueError("`epred_rows` contains invalid row indices.")

    raw = en[rows, np.arange(n_new)]
    fitted_mean = np.nanmean(et, axis=0)
    y_arr = np.asarray(y_train, dtype=float)
    residuals = y_arr - fitted_mean
    residuals[~np.isfinite(residuals)] = 0.0

    eps = float(np.sqrt(np.finfo(float).eps))
    if residuals.size >= 2 and float(np.std(residuals, ddof=1)) > eps:
        residuals = residuals - float(np.mean(residuals))
        raw = raw + residuals[np.asarray(donor_rows, dtype=int)] * float(residual_scale)

    return reconstruct_column(raw, template)
