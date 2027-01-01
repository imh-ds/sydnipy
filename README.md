# sydnipy

New here? Start with the [tutorial](docs/tutorial.md), a short robustness check on the bundled `grit` dataset.

`sydnipy` is the Python port of [`sydni`](https://github.com/imh-ds/sydni) (`v0.2.0`, commit `7af49f4`): **synthetic data augmentation with noise-informed shrinkage** for robustness and sensitivity checks in settings affected by small samples, subgroup imbalance, or modest perturbations of observed structure.

> **Important:** `sydnipy` uses Python-native backends (`numpy`/`scipy`, `scikit-learn`, `pymc-bart`, and `bambi` + `pymc`) instead of R's `corpcor`/`psych`/`huge`/`dbarts`/`brms`/Stan stack. See [docs/backend_differences.md](docs/backend_differences.md) for every backend, parameter, RNG, and verification difference relative to R `sydni`.

## Scope and intended use

`sydnipy` is intended to support:

- Generating perturbed synthetic datasets from an observed sample
- Sensitivity analyses testing whether downstream conclusions stay stable under sampling noise and distributional perturbations
- Five synthesis engines: Gaussian copula, latent factor, sparse graphical, nonlinear BART, and conditional Bayesian regression

`sydnipy` is **not**:

- A standalone guarantee of privacy or disclosure protection
- A general solution for recovering population truth from undersized samples
- A substitute for domain-specific validation of synthetic data quality

## Installation

Core installation (lightweight — `numpy`, `scipy`, and `pandas` only; includes `engine="copula"` and `engine="factor"`):

```bash
pip install "git+https://github.com/imh-ds/sydnipy.git"
# or from a local clone:
pip install -e .
```

Optional engine extras:

```bash
pip install -e ".[graphical]"   # scikit-learn graphical lasso
pip install -e ".[bart]"        # pymc + pymc-bart
pip install -e ".[brm]"         # bambi + pymc
pip install -e ".[all,dev]"     # everything + pytest & ruff
```

> **External dependencies (none required):** Core `sydnipy` (`copula`, `factor`, noise, calibration, and `load_grit()`) depends only on `numpy`, `scipy`, and `pandas`. `[graphical]` adds `scikit-learn`. `[bart]` and `[brm]` install via `pip` and run out of the box with PyTensor's Python fallback — **no C++ compiler, MSYS2, or conda is required**.
>
> **Optional accelerators (Windows):** For large MCMC/ADVI runs with `[bart]` or `[brm]`, you can optionally enable a faster PyTensor backend via `PYTENSOR_FLAGS`:
> - `PYTENSOR_FLAGS="mode=NUMBA"` (uses `numba`, already installed by `[bart]`, no external compiler needed).
> - An existing `g++` (e.g., Rtools45's `g++` on Windows, or MSYS2/MinGW `g++`) via `PYTENSOR_FLAGS="cxx=<path-to-g++>"` (note: cold compilation adds startup overhead, and pip-installed PyTensor may warn about missing linked BLAS; conda `gxx` + BLAS avoids that warning if you already use conda).
>
> The `[bart]` and `[brm]` extras currently pin `matplotlib>=3.9,<3.11` to avoid an upstream `arviz_plots 0.8.x` import incompatibility with `matplotlib 3.11`.

## Quick start

```python
from sydnipy import load_grit, sydni

# Synthesized columns must be numeric, integer, or pandas Categorical with no NaNs
grit_complete = load_grit().dropna().reset_index(drop=True)

result = sydni(
    data=grit_complete,
    variables=[f"o{i}" for i in range(1, 11)] + [f"e{i}" for i in range(1, 11)],
    covariates=["gs1", "gs2"],
    n_aug=100,
    engine="copula",
    seed=123,
)

print(result.data.head())
print(result.meta["effective_augmentation_ratio"])
```

The returned `SydniResult` has three attributes (also accessible as `result["models"]`, `result["data"]`, `result["meta"]`):

- `models`: fitted model objects or engine-specific model summaries
- `data`: the synthetic `pandas.DataFrame`
- `meta`: lightweight metadata with generation settings and an input summary (not the original dataset)

## Engines

| Engine | Extra | Python backend | R `sydni` equivalent | Best for |
|---|---|---|---|---|
| `"copula"` | core | `numpy`, `scipy`, `pandas` (analytical Schäfer–Strimmer shrinkage) | `copula` + `corpcor` | Dense dependence preservation & subgroup-aware synthesis |
| `"factor"` | core | Pure `numpy`/`scipy` (`minres` FA + Olsson polychoric) | `psych` | Ordinal / Likert item batteries & latent psychometric structure |
| `"graphical"` | `[graphical]` | `scikit-learn` (`graphical_lasso`) + NPN transform + EBIC | `huge` | Sparse direct conditional-dependence structure |
| `"bart"` | `[bart]` | `pymc-bart` + `pymc` | `dbarts` | Nonlinear conditional synthesis & interactions |
| `"brm"` | `[brm]` | `bambi` + `pymc` | `brms` (`rstan`/`cmdstanr`) | Explicit Bayesian regression & measurement-aware block-score donor synthesis |

### Choosing an engine

- **`"copula"`:** preserving overall joint dependence, subgroup-aware synthesis without explicit regression formulas.
- **`"factor"`:** psychometric item batteries where latent common-factor structure matters more than pairwise observed correlations. *(Unlike R, requires no optional package in `sydnipy`.)*
- **`"graphical"`:** sparse direct conditional dependence / network-like structure.
- **`"bart"`:** suspected nonlinearities or interactions while keeping native covariate conditioning (ordinal-like columns are treated numerically with a warning).
- **`"brm"`:** explicit conditional regression structure, mixed outcome families, or measurement-aware block-score donor reconstruction.

## Automatic shrinkage and group balancing

When `measurement_blocks` are supplied (plain `dict` or `cscore`-style `{"lower": ..., "higher": ...}`), omitted shrinkage is calculated from the effective returned augmentation:

```python
lam = 1 / (1 + n_aug / len(data))
```

If `sydni()` generates a larger internal candidate pool to retain a target group, that candidate count does not make shrinkage more aggressive. Pass `between_block_shrink="auto"` explicitly without blocks to treat every synthesized variable as a singleton family.

```python
balanced = sydni(
    data=df,
    variables=item_vars,
    covariates=["gender"],
    engine="copula",
    balance_by="gender",
    balance_value="man",
    between_block_shrink="auto",
    seed=123,
)
```

For a manually chosen final augmentation size, use `n_aug`, `retain_by`, and `retain_value`.

## Noise controls

`sydnipy` perturbs feeder data before fitting or sampling via `inject_noise()` / `add_noise()`:

- `noise_method="discrete"`: adds `-1`, `0`, or `+1` for integer-like/categorical data; uniform noise scaled by SD for continuous data.
- `noise_method="gaussian"`: Gaussian noise scaled by variable SD.
- `noise_method="truncnormal"`: truncated Gaussian noise scaled by variable SD (default).
- `noise_method="random"`: uniform noise in `[-r, r]`.

Key parameters: `p` (discrete jump probability when `c="auto"`), `f` (continuous noise variance ratio when `c="auto"`), `c` (direct scale in `(0, 1)` or `"auto"`), `r` (direct bound for `"random"`), and `noise_bounds` (optional `(lo, hi)` clamp).

## BRM shrinkage controls (`bambi` + `pymc`)

For `engine="brm"`, slope priors shrink as `base_sd / (1 + effective_n_aug / n_obs) ** k`, and `sd_scale` scales the empirical normal intercept prior for Gaussian outcomes.

**Backend notes (vs. R `brms`/Stan):**
- Default `backend` is `"pymc"`. `thin` and `backend` are currently accepted for API parity and ignored.
- `algorithm="fullrank"` maps to PyMC `fullrank_advi`; `"meanfield"` maps to `advi`; `"sampling"` (and `"pathfinder"`, `"laplace"`, `"fixed_param"`) run `bambi.Model.fit(...)` (MCMC).
- Variational algorithms can be unstable on very small or sparse designs; prefer training on the full sample rather than pre-filtering to a tiny subgroup.

## Differences from R `sydni`

Key differences (full table in [docs/backend_differences.md](docs/backend_differences.md)):

- **Python-native backends:** `engine="factor"` has zero optional dependencies; `graphical`, `bart`, and `brm` use `scikit-learn`, `pymc-bart`, and `bambi` + `pymc` respectively (with documented hyperparameter mapping differences).
- **Isolated RNG:** `seed=None` (instead of `seed=NA`); deterministic child `numpy.random.Generator` instances never mutate global RNG state. Draws are reproducible within Python, not bit-for-bit identical to R.
- **Unexported legacy code omitted:** R's unexported `R/shrink_effect.R` and benchmark scripts (`inst/benchmarks/`) are not ported.
- **Verification status:** Exact golden parity is verified for core deterministic helpers; live tests passed for all 5 engines on Python `3.11.9` (including all non-Gaussian `brm` families, `cscore` higher-order `brm`, and mixed binary/ordinal/continuous `bart`); and a lean single-core end-to-end R-vs-Python parity benchmark on `grit` is documented in [docs/parity_benchmark.md](docs/parity_benchmark.md).

## Interpretation and reporting guidelines

Treat `sydnipy` analyses strictly as **secondary robustness checks**, not as extra empirical evidence:

- Report the original-sample analysis first, and `sydnipy` alongside it.
- Do not interpret smaller augmented standard errors or augmentation-only significance as confirmatory evidence.
- Report the `sydnipy` version and key settings from `result.meta` (`engine`, `n_aug`, `noise_method`, `p`/`f`/`c`, `predictor_method`, `predictor_k`, `base_sd`, `k`, `between_block_shrink`, `algorithm`, `backend`, `seed`).

See [docs/methodology.md](docs/methodology.md) for the full workflow, known limitations, and suggested manuscript wording.

## Repository layout

| Path | What it holds |
|---|---|
| `src/sydnipy/` | Package source code, 5 synthesis engines, and bundled `data/grit.csv` |
| `tests/` | Unit tests, live smoke tests, and golden R parity fixtures (`tests/fixtures/`) |
| `docs/` | [tutorial.md](docs/tutorial.md), [methodology.md](docs/methodology.md), [backend_differences.md](docs/backend_differences.md), and [parity_benchmark.md](docs/parity_benchmark.md) |
| `examples/` | Runnable example scripts (`grit_robustness_check.py`) |
| `scripts/` | Developer tooling (`export_grit_from_r.R`) |
| `.github/workflows/` | Continuous integration (`ci.yml`) |
| `pyproject.toml`, `LICENSE`, `CHANGELOG.md`, `CITATION.cff` | Package metadata, GPL-2.0-or-later license, changelog, and citation |

## License

`sydnipy` is released under GPL-2.0-or-later (full text in [LICENSE](LICENSE)), matching the upstream `sydni` R package.

## Citation

If you use `sydnipy` in published work, please cite both the Python port and the upstream R package (see [CITATION.cff](CITATION.cff)):

> Im, H. (2025). *sydni: Synthetic data augmentation with noise-informed shrinkage*. GitHub repository. <https://github.com/imh-ds/sydni>
>
> Im, H. (2026). *sydnipy: Synthetic data augmentation with noise-informed shrinkage for Python* (version 0.1.0). GitHub repository. <https://github.com/imh-ds/sydnipy>
