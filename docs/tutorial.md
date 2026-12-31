# A `sydnipy` tutorial: robustness checks with synthetic data

An informal walkthrough of `sydnipy`, mirroring `sydni`'s tutorial using the bundled `grit` dataset (personality items and two covariates). It uses the Gaussian copula engine, which requires only core dependencies (`numpy`, `scipy`, `pandas`). Synthetic augmentation is used here as a sensitivity check, not as extra empirical evidence.

```bash
pip install "git+https://github.com/imh-ds/sydnipy.git"
# or, from a local clone:
pip install -e .
```

## 1. Prepare the observed data

`sydnipy` expects complete data in the columns it synthesizes, so drop incomplete rows (or impute them) first.

```python
import numpy as np
import pandas as pd
from sydnipy import load_grit, sydni

grit = load_grit()
grit_complete = grit.dropna().reset_index(drop=True)
len(grit_complete)
# 442

openness = [f"o{i}" for i in range(1, 11)]
extraversion = [f"e{i}" for i in range(1, 11)]
items = openness + extraversion
```

## 2. Generate synthetic rows

`variables` are the columns to synthesize, `covariates` define the subgroups the engine conditions on, and `n_aug` is the number of synthetic rows returned.

```python
result = sydni(
    data=grit_complete,
    variables=items,
    covariates=["gs1", "gs2"],
    n_aug=200,
    engine="copula",
    seed=123,
)

result.keys()
# ['models', 'data', 'meta']
result.data.shape
# (200, 22)
```

`result` is a `SydniResult` supporting both attribute access (`result.data`) and dict-like access (`result["data"]`). It holds fitted model summaries (`models`), the synthetic `DataFrame` (`data`), and lightweight generation metadata (`meta`):

```python
round(result.meta["effective_augmentation_ratio"], 7)
# 0.4524887
result.meta["noise_method"]
# 'truncnormal'
```

Unlike R's `set.seed()`, `sydnipy` uses isolated `numpy.random.Generator` instances internally, so calling `sydni(..., seed=123)` never mutates your global NumPy RNG state.

## 3. Compare observed and synthetic data

Check marginal distributions via item means, then dependence structure via the pairwise correlation matrix.

```python
syn = result.data
mean_diff = (syn[items].mean() - grit_complete[items].mean()).describe()
# min: -0.259, 25%: -0.158, 50%: -0.102, mean: -0.097, 75%: -0.053, max: 0.135

cor_obs = grit_complete[items].corr().to_numpy()
cor_syn = syn[items].corr().to_numpy()
triu = np.triu_indices_from(cor_obs, k=1)
float(np.mean(np.abs(cor_obs[triu] - cor_syn[triu])))
# 0.089183
```

## 4. Refit a downstream analysis

Suppose the analysis relates mean extraversion to mean openness. Fit OLS on the observed sample alone, then on the observed sample plus the synthetic rows.

```python
def ols_slope_se(df: pd.DataFrame) -> tuple[float, float]:
    x = df[openness].mean(axis=1).to_numpy()
    y = df[extraversion].mean(axis=1).to_numpy()
    xc = x - x.mean()
    slope = float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))
    resid = (y - y.mean()) - slope * xc
    se = float(np.sqrt(np.sum(resid**2) / (len(x) - 2) / np.dot(xc, xc)))
    return round(slope, 6), round(se, 6)

ols_slope_se(grit_complete[items])
# (0.245829, 0.066492)
ols_slope_se(pd.concat([grit_complete[items], syn[items]], ignore_index=True))
# (0.246256, 0.054458)
```

Compare the slope first: if it keeps its sign and rough magnitude, the conclusion is stable under this perturbation; if it shifts substantially, treat the finding as fragile and report that. **Do not report the standard error or p-value from the augmented fit as empirical evidence** — the synthetic rows add no new population information, so the smaller SE reflects added row count, not added evidence.

## 5. Measurement-aware automatic shrinkage

When synthesizing multi-item scales, pass `measurement_blocks` to protect within-scale reliability and shrink only between-scale correlations using $\lambda = 1 / (1 + n_{\mathrm{aug}} / n_{\mathrm{obs}})$:

```python
ma_out = sydni(
    data=grit_complete,
    variables=items,
    engine="copula",
    measurement_blocks={"openness": openness, "extraversion": extraversion},
    between_block_shrink="auto",
    n_aug=200,
    seed=123,
)

meta = ma_out.models["all"]
round(meta["between_block_shrink"], 6)
# 0.688474
f"{meta['within_family_correlation_max_change']:.3e}"
# '3.331e-16'
round(meta["structural_correlation_error_raw"], 6), round(meta["structural_correlation_error_calibrated"], 6)
# (0.074095, 0.00063)
```

## 6. Where to go next

- Other engines (`"factor"`, `"graphical"`, `"bart"`, `"brm"`) — see the [README](../README.md) for when to choose each one and optional install extras.
- Validation workflow, reporting guidelines, and suggested manuscript wording — see [methodology.md](methodology.md).
- Every backend, parameterization, RNG, and verification difference vs. R `sydni` — see [backend_differences.md](backend_differences.md).
