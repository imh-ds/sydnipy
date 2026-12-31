# Changelog

## 0.1.0 (unreleased)

Initial Python port of the `sydni` v0.2.0 R package (commit `7af49f4`).

### Added
- Core API (`numpy`, `scipy`, `pandas`): `sydni()`, `engine_copula()`,
  `add_noise()`, `inject_noise()`, and `load_grit()`.
- Shared core subsystems: analytical Schäfer–Strimmer `cor_shrink()`,
  PD correlation/covariance stabilization, empirical quantile mapping
  (types 1 and 8), normalized mutual information predictor selection,
  plain and `cscore`-style hierarchical `measurement_blocks`,
  Iman–Conover structural-family bundle calibration (25 deterministic
  draws), target-group retention, and largest-group balancing.
- Optional Python-native engines:
  - `engine_graphical()` (`sydnipy[graphical]`): `scikit-learn` graphical
    lasso with nonparanormal transform and EBIC / fixed-lambda selection.
  - `engine_factor()` (`sydnipy[factor]`): self-contained NumPy/SciPy
    `minres` factor analysis and polychoric correlation (Pearson fallback).
  - `engine_bart()` (`sydnipy[bart]`): `pymc-bart` nonlinear conditional
    synthesis with residual-donor posterior-predictive mode.
  - `engine_brm()` (`sydnipy[brm]`): `bambi` + `pymc` conditional Bayesian
    regression with dynamic shrinkage priors and measurement-aware
    block-score donor reconstruction.

### Intentional differences from R `sydni`
- Uses explicit `numpy.random.Generator` instances instead of mutating
  global RNG state.
- Omits unexported legacy helpers (`R/shrink_effect.R`).
- Uses Python-native backends (`scikit-learn`, NumPy/SciPy, `pymc-bart`,
  `bambi` + `pymc`) instead of R/Stan toolchains.
