# Differences between `sydnipy` (Python) and `sydni` (R)

`sydnipy` (`v0.1.1`) is ported from [`sydni`](https://github.com/imh-ds/sydni) (`v0.2.0`, commit `7af49f4`). It preserves the same high-level API, shrinkage formulas, measurement-block semantics, and Iman–Conover calibration algorithm, but uses **Python-native backends** to avoid external R, Stan, and CmdStan toolchain dependencies.

Because the underlying libraries differ, **synthetic draws are not bit-for-bit identical between R and Python**, and several engine hyperparameters map differently. This document lists every intentional difference, limitation, and verification status.

---

## 1. Engine-by-engine backend mapping

| Engine | R `sydni` backend | Python `sydnipy` backend | Install extra | Key behavioral / parameterization differences |
|---|---|---|---|---|
| `"copula"` | `copula::normalCopula` + `corpcor::cor.shrink` | Pure `numpy`, `scipy`, `pandas` (analytical Schäfer–Strimmer `cor_shrink()`) | Core (none) | Algorithm matches R directly (`cor_shrink` verified to `1e-10` vs. `corpcor`). Uses `make_structural_matrix()` for `Categorical` columns and clamps only numeric/integer columns (matches `sydni` commit `7af49f4`). Returns a metadata dict `{"type": "normal", "dim": ..., "dispstr": "un"}` in `models[group]["copula"]` instead of an R `normalCopula` S4 object. |
| `"factor"` | `psych::polychoric` + `psych::fa(fm="minres")` | Self-contained `numpy`/`scipy` (Olsson two-step polychoric + `L-BFGS-B` MINRES) | Core (none) | **Zero optional deps in Python** (unlike R, which requires `psych`). Polychoric correlation is used only when every active variable has `<= 12` unique values; higher-cardinality variables automatically fall back to pairwise Pearson. MINRES applies a soft Heywood penalty (`h2 > 0.995`) and bounds loadings to `[-0.999, 0.999]`. `extraction_method` and `threshold_method` are accepted in `engine_control` for interface parity; only unrotated `minres` and empirical quantile reconstruction are currently implemented. |
| `"graphical"` | `huge::huge(method="glasso")` + `huge::huge.npn` + `huge::huge.select` | `scikit-learn` (`graphical_lasso`) + pure `numpy`/`scipy` Winsorized rank-normal transform + EBIC | `[graphical]` | Uses a 10-point `np.geomspace` λ path from `max_offdiag` down to `0.01 * max_offdiag` (`max_iter=500`, `mode="cd"`; configurable via optional `n_lambda=10` and `lambda_min_ratio=0.01` in `engine_control`) rather than `huge`'s C++ glasso path. EBIC penalty formula matches R: `gamma_eff = min(1, ebic_gamma + 0.15 * log1p(aug_ratio) * k)`. Small/sparse synthetic matrices may trigger `scikit-learn` `ConvergenceWarning`s. `models[group]["huge_fit"]` is omitted; `selection` stores a dict with `criterion`, `lambda`, `ebic`, `opt_icov`, and `path_lambdas`. |
| `"bart"` | `dbarts::bart` | `pymc-bart` + `pymc` | `[bart]` | `k_bart` does **not** directly map to `dbarts`'s terminal-node prior parameter `k`; in `sydnipy`, `effective_k = k_bart * (1 + aug_ratio)^k` scales the residual noise prior `sigma ~ HalfNormal(max(sd(y) / max(effective_k, 0.5), 1e-3))`. `effective_base` and `effective_power` pass directly to `pymc_bart.BART(alpha=..., beta=...)`. Binary targets (including `Categorical` and `{1, 2}`) are internally mapped to `{0, 1}` for fitting/Bernoulli draws and mapped back to observed values/categories afterward. Uses 1 chain (`cores=1`) with `draws=num_draws` and `tune=num_burn`. `models[var]` stores an ArviZ `InferenceData` object instead of a `dbarts` fit. |
| `"brm"` | `brms::brm` (`rstan` / `cmdstanr`) | `bambi` + `pymc` | `[brm]` | Default `backend` is `"pymc"` (not `"rstan"`/`"cmdstanr"`). **Parameters accepted for signature parity but currently ignored:** `thin` and `backend`. **Algorithm mapping:** `"fullrank"` → PyMC `fullrank_advi` (`n=max(200, iter*4)`), `"meanfield"` → PyMC `advi`, and `"sampling"` / `"pathfinder"` / `"laplace"` / `"fixed_param"` → `bambi.Model.fit(...)` (PyMC MCMC sampling; Pathfinder/Laplace/fixed-param are **not** separate backends and emit a `UserWarning` on fallback). **Ordinal `cumulative` note:** Bambi requires an ordered `Categorical` response (integer Likert columns are converted internally on a copy) and returns 0-based codes for `bernoulli`/`categorical`/`cumulative` (mapped back to labels/values internally); when ADVI is requested for `cumulative`, `sydnipy` emits a warning and falls back to 1-chain MCMC `model.fit(...)` to avoid an upstream PyMC/Bambi `CoordinateValidationError`. Item-wise `engine_brm()` uses `effective_n_aug` for shrinkage priors (matching `sydni` commit `7af49f4`). `models[var]` stores a `bambi.Model` instead of a `brmsfit`. |

---

## 2. API, data-type, and RNG differences

| Area | R `sydni` | Python `sydnipy` |
|---|---|---|
| Missing seed / unseeded default | `seed = NA` | `seed = None` (non-finite floats also behave as unseeded) |
| RNG handling | `with_seed()` saves/restores `.Random.seed` | Isolated `numpy.random.Generator` instances via `_rng.make_rng()`; caller's global NumPy/Python RNG is **never** mutated |
| Cross-language exact draws | R Mersenne Twister | NumPy PCG64 — reproducible within Python for a fixed `seed`, **not** bit-for-bit identical to R |
| Data containers | `data.frame` / `tibble`, `factor`, `ordered` | `pd.DataFrame`, `pd.Categorical(ordered=False/True)`, integer/float (incl. pandas nullable `Int64`) |
| Bundled dataset | `data(grit, package = "sydni")` | `load_grit()` reading `sydnipy/data/grit.csv` via `importlib.resources` |
| Return objects | Named `list(models, data, meta)` / `list(models, data)` | `SydniResult(models, data, meta)` / `EngineResult(models, data)` dataclasses supporting both attribute access (`.data`) and dict-like indexing (`["data"]`) |
| Measurement blocks | Named `list` or `cscore::composite_list()`-style list | Named `dict[str, list[str]]` or `{"lower": {...}, "higher": {...}}` dict |
| Noise column selection | `dplyr` tidyselect in `add_noise()` | Explicit `variables: Sequence[str] | None` list in `add_noise()` |
| Missing `f` in `copula` | Fixed in `sydni` commit `7af49f4` | Fixed from day one (`f` forwarded to `add_noise()`) |
| Omitted unexported helpers | `R/shrink_effect.R` (hardcoded `[1, 5]`), `R/quiet_brm.R`, `inst/benchmarks/` | Intentionally omitted from `sydnipy` |
| Error types | R `stop()` | Standard Python exceptions (`ValueError`, `TypeError`, `ImportError`, `RuntimeError`) |

---

## 3. External dependencies & performance notes

- **Zero external system requirements:** Core `sydnipy` (`copula`, `factor`, `add_noise`, `inject_noise`, `load_grit`) requires only `numpy`, `scipy`, and `pandas`. `[graphical]` adds `scikit-learn`. `[bart]` and `[brm]` install via `pip` and run out of the box using PyTensor's Python fallback — **no C++ compiler, MSYS2, or conda is required**.
- **Optional PyTensor accelerators (Windows):** For large MCMC/ADVI runs, you can optionally set `PYTENSOR_FLAGS="mode=NUMBA"` (uses `numba`, already installed by `[bart]`, no external compiler) or `PYTENSOR_FLAGS="cxx=<path-to-g++>"` if you already have a `g++` toolchain (e.g., Rtools45 or MSYS2). Cold compilation overhead can actually make small runs slower than the Python fallback:

| PyTensor mode (Windows, 11 BART+BRM smoke tests) | External dep? | Runtime |
|---|---|---|
| Python fallback (default) | None | `47.55s` |
| `PYTENSOR_FLAGS="mode=NUMBA"` | None (pip `numba`) | `103.96s` cold |
| Rtools45 `g++ 14.2.0` | Yes (pre-installed) | `127.72s` cold (with pip-BLAS warning) |

- **Dependency pin:** `[bart]`, `[brm]`, and `[all]` currently pin `matplotlib>=3.9,<3.11` because `arviz_plots 0.8.x` imports `matplotlib.style.core`, which was removed in `matplotlib 3.11`.

---

## 4. Current verification status

| Area | Status | Notes |
|---|---|---|
| Exact deterministic helper parity vs. R | Verified | `cor_shrink`, `stabilize_correlation_matrix`, `normalized_mi_scores`, `compute_retention_candidate_n`, `empirical_quantile_map` (types 1 & 8), `compute_auto_shrinkage`, `shrink_cormat` tested in `tests/test_parity_golden.py` against `tests/fixtures/r_golden.json`. |
| Core, `copula`, `factor`, `graphical`, API tests | Verified | 43 passed (non-BRM/BART suite, incl. `v0.1.1` regression tests) on Python `3.11.9` (`ruff` clean). |
| `bart` & `brm` live smoke tests | Verified (narrow scope) | Gaussian item-wise `brm`, 2-item block-score donor `brm`, and continuous measurement-aware `bart` passed on Python `3.11.9` (`pymc 5.28.5`, `pymc-bart 0.11.0`, `bambi 0.17.2`). |
| Non-Gaussian `brm` / binary `bart` live fits | Verified | Live PyMC/Bambi/pymc-bart tests passed on Python `3.11.9` for `bernoulli`, `cumulative` (int & ordered `Categorical`), `categorical`, `poisson`, `negativebinomial`, `beta`, `cscore` higher-order `brm`, and mixed binary/ordinal/continuous `bart`. |
| End-to-end distributional parity vs. R | Verified (lean) | Single-core side-by-side benchmark across all 5 engines on `grit` (`n = 442`, flat + measurement-aware) documented in [parity_benchmark.md](parity_benchmark.md). Structural targets match to 4 decimals, realized `r_gen` within `0.0020`, within-family change `≤ 3.7e-16`, 100% support preservation. Notes `graphical flat` sparsity variance and `pymc-bart` Python-fallback runtime vs. `dbarts`. |
| Python versions for `[bart]`/`[brm]` | `3.11.9` verified | `requires-python = ">=3.11"`; PyMC-stack wheel availability on Python `3.12`–`3.14` has not been verified locally. |
