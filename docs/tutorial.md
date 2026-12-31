# `sydnipy` tutorial

This walkthrough mirrors `sydni`'s tutorial using the bundled `grit` dataset (500 rows × 63 columns of Big 5 and Grit Scale 1–5 Likert items).

```python
from sydnipy import load_grit, sydni

grit = load_grit()
complete = grit.dropna()

openness = [f"o{i}" for i in range(1, 6)]
extraversion = [f"e{i}" for i in range(1, 6)]

# 1. Basic Gaussian copula robustness check (zero optional dependencies)
out = sydni(
    data=complete,
    variables=openness + extraversion,
    covariates=["gs1"],
    engine="copula",
    noise_method="discrete",
    p=0.25,
    n_aug=100,
    seed=123,
)

print(out.data.head())
print("Effective augmentation ratio:", out.meta["effective_augmentation_ratio"])

# 2. Measurement-aware synthesis with automatic shrinkage
ma_out = sydni(
    data=complete,
    variables=openness + extraversion,
    engine="copula",
    measurement_blocks={
        "openness": openness,
        "extraversion": extraversion,
    },
    between_block_shrink="auto",
    n_aug=100,
    seed=123,
)

meta = ma_out.models["all"]
print("Auto lambda:", meta["between_block_shrink"])
print("Max within-family corr change:", meta["within_family_correlation_max_change"])
print("Structural corr MAE (raw -> calibrated):",
      meta["structural_correlation_error_raw"], "->",
      meta["structural_correlation_error_calibrated"])
```

## Notes
- Synthesized columns must be numeric, integer, or pandas `Categorical` with no missing values (`dropna()` or impute first).
- Use `seed=<int>` for reproducible output. Unlike R's `set.seed()`, `sydnipy` uses isolated `numpy.random.Generator` instances and never mutates global RNG state.
- Treat SYDNI output as a **secondary sensitivity / robustness analysis**, not as additional empirical sample size or a standalone privacy guarantee.
