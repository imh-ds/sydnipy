# Changelog

## 0.1.1 (2026-12-31)

Post-`v0.1.0` audit: bug fixes, input validation, performance speedups, and optional `graphical` λ-path controls.

### Fixed
- `engines/factor.py`: moved fallback RNG construction outside item loops so fallback synthesis draws independent uniform vectors per item instead of collapsing to +1.0 rank correlation.
- `stats.py`: `reconstruct_column()` preserves `NaN` values (`Categorical` code `-1`; pandas nullable `Int64` for integer/integer-like templates).
- `mi.py`: fixed operator precedence in `if not others or (predictor_k <= 0 and predictor_method != "full"):`.
- `noise.py`: validate finite non-bool numeric `c` (`0 < c < 1` for `"discrete"`, `c > 0` for `"gaussian"` and `"truncnormal"`).
- `api.py`: reject non-scalar `retain_value` inputs.
- `engines/brm.py`: emit a `UserWarning` when `algorithm` is `"pathfinder"`, `"laplace"`, or `"fixed_param"` and falls back to MCMC `model.fit(...)`; pass `inplace=False` for Gaussian `model.predict(..., kind="response_params")`.
- `calibration.py`: removed unused `make_numeric_design_matrix` import and duplicate `pd.get_dummies(cov_frame)` call.

### Changed / Improved
- `engines/factor.py`: replaced the nested scalar `scipy.stats.multivariate_normal.cdf` loop in `_polychoric_pair()` with vectorized 20-point Gauss–Legendre Drezner–Wesolowsky quadrature (~20× faster `factor flat` from `3.72s` to `0.184s` and ~6.8× faster `factor ma` from `1.14s` to `0.168s` on `grit`, `n = 442`, `n_aug = 200`, single-core).
- `calibration.py`: score candidate Iman–Conover permutations directly on precomputed `raw_scores` and permute the DataFrame once for the winning draw (`copula ma` from `0.23s` to `0.141s` on `grit`).
- `engines/copula.py`, `engines/factor.py`, `engines/graphical.py`: replaced repeated `group_id.astype(str) == g` scans with single `groupby("group_id", sort=False)` lookups.
- `engines/graphical.py`: exposed optional `n_lambda=10` and `lambda_min_ratio=0.01` in `engine_control` (defaults unchanged).

## 0.1.0 (2026-12-31)

Initial Python port of the `sydni` v0.2.0 R package (commit `7af49f4`).

### Added
- **Core package** (`numpy`, `scipy`, `pandas` only): `sydni()`,
  `engine_copula()`, `engine_factor()`, `add_noise()`, `inject_noise()`,
  and `load_grit()`.
- **Shared core subsystems:** analytical Schäfer–Strimmer `cor_shrink()`,
  PD correlation/covariance stabilization, empirical quantile mapping
  (Hyndman–Fan types 1 and 8), normalized mutual information predictor
  selection, plain and `cscore`-style hierarchical `measurement_blocks`,
  Iman–Conover structural-family bundle calibration (25 deterministic
  draws), target-group retention, and largest-group balancing.
- **Optional Python-native engines:**
  - `engine_graphical()` (`sydnipy[graphical]`): `scikit-learn`
    `graphical_lasso` with nonparanormal transform and EBIC / fixed-lambda
    selection.
  - `engine_bart()` (`sydnipy[bart]`): `pymc-bart` + `pymc` nonlinear
    conditional synthesis with residual-donor posterior-predictive mode.
  - `engine_brm()` (`sydnipy[brm]`): `bambi` + `pymc` conditional Bayesian
    regression with dynamic shrinkage priors and measurement-aware
    block-score donor reconstruction.
- **Documentation & tests:** `docs/tutorial.md` (with verified outputs),
  `docs/methodology.md`, `docs/backend_differences.md`,
  `examples/grit_robustness_check.py`, `scripts/export_grit_from_r.R`,
  golden R parity fixtures (`tests/fixtures/r_golden.json`), and live
  smoke tests for all five engines.
- **Packaging:** `pyproject.toml`, `LICENSE` (GPL-2.0-or-later),
  `CITATION.cff`, and `.github/workflows/ci.yml`. Pinned
  `matplotlib>=3.9,<3.11` in `[bart]`, `[brm]`, and `[all]` to avoid an
  upstream `arviz_plots 0.8.x` import incompatibility with `matplotlib 3.11`.

### Intentional differences from R `sydni`
See `docs/backend_differences.md` for the full comparison table. Highlights:
- Uses explicit `numpy.random.Generator` instances (`seed=None` default)
  instead of mutating global RNG state.
- `engine_factor()` is self-contained (NumPy/SciPy `minres` + Olsson
  polychoric) and requires no optional package.
- Uses Python-native backends (`scikit-learn`, `pymc-bart`,
  `bambi` + `pymc`) instead of R/Stan toolchains; in `engine_brm()`,
  `thin` and `backend` are accepted for signature parity and ignored,
  and non-variational `algorithm` values run `bambi.Model.fit(...)`.
- `engine_brm()` (`sydnipy[brm]`): coerces integer `cumulative` responses to
  ordered `Categorical`, maps Bambi's 0-based `bernoulli`/`categorical`/
  `cumulative` codes back to labels/values, and falls back to 1-chain
  MCMC `model.fit(...)` with a warning when ADVI is requested for
  `cumulative` (avoids an upstream PyMC/Bambi `CoordinateValidationError`).
- `engine_bart()` (`sydnipy[bart]`): maps binary targets (including
  `Categorical` and `{1, 2}`) to `{0, 1}` for fitting/Bernoulli draws and
  restores original values/categories; passes `cores=1` explicitly for
  Windows multiprocessing safety.
- Omits unexported legacy helpers (`R/shrink_effect.R`, `R/quiet_brm.R`)
  and R's benchmark scripts (`inst/benchmarks/`).
