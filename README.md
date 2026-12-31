# sydnipy

Python port of [`sydni`](https://github.com/imh-ds/sydni) (v0.2.0, commit `7af49f4`): **Synthetic Data Augmentation with Noise-Informed Shrinkage** for robustness and sensitivity checks.

Start with the [tutorial](docs/tutorial.md) for a short walkthrough on the bundled `grit` dataset.

## Installation

Core installation (lightweight: `numpy`, `scipy`, `pandas` only — includes `engine="copula"` and `engine="factor"`):

```bash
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
> The `[bart]` and `[brm]` extras currently pin `matplotlib<3.11` to avoid an upstream `arviz_plots 0.8.x` import incompatibility with `matplotlib 3.11`.

## Quick start

```python
from sydnipy import load_grit, sydni

grit = load_grit().dropna()

result = sydni(
    data=grit,
    variables=[f"o{i}" for i in range(1, 11)] + [f"e{i}" for i in range(1, 11)],
    covariates=["gs1", "gs2"],
    n_aug=100,
    engine="copula",
    seed=123,
)

print(result.data.head())
print(result.meta["effective_augmentation_ratio"])
```

## Engines

| Engine | Extra | Backend | Best for |
|---|---|---|---|
| `"copula"` | core | `numpy`, `scipy`, `pandas` (analytical Schäfer–Strimmer shrinkage) | Dense dependence preservation & subgroup-aware synthesis |
| `"factor"` | core | Pure `numpy`/`scipy` (`minres` FA + Olsson polychoric) | Ordinal / Likert item batteries & latent psychometric structure |
| `"graphical"` | `[graphical]` | `scikit-learn` (`graphical_lasso`) + NPN transform + EBIC | Sparse direct conditional-dependence structure |
| `"bart"` | `[bart]` | `pymc-bart` + `pymc` | Nonlinear conditional synthesis & interactions |
| `"brm"` | `[brm]` | `bambi` + `pymc` | Explicit Bayesian regression & measurement-aware block-score donor synthesis |

## Repository layout

| Path | What it holds |
|---|---|
| `src/sydnipy/` | Package source code, engines, and bundled `data/grit.csv` |
| `tests/` | Unit tests and golden cross-language parity fixtures (`tests/fixtures/`) |
| `docs/` | Informal walkthrough tutorial (`docs/tutorial.md`) |
| `examples/` | Runnable example scripts |
| `scripts/` | Developer tooling (e.g. exporting `grit.csv` and golden fixtures from R) |
| `.github/workflows/` | Continuous integration (`ci.yml`) |
| `pyproject.toml`, `LICENSE`, `CHANGELOG.md`, `CITATION.cff` | Package metadata, GPL-2.0-or-later license, changelog, and citation |

## License

`sydnipy` is released under GPL-2.0-or-later, matching the upstream `sydni` R package.

## Citation

> Im, H. (2025). *sydni: Synthetic data augmentation with noise-informed shrinkage*. GitHub repository. <https://github.com/imh-ds/sydni>
