# SYDNI methodology and validation workflow (Python)

This guide adapts `sydni`'s methodology vignette for `sydnipy`. For Python-native backend differences, see [backend_differences.md](backend_differences.md).

## Purpose

SYDNI (*Synthetic Data Augmentation with Noise-Informed Shrinkage*) is designed for **robustness and sensitivity checks**, not for claiming that synthetic augmentation recovers population truth. The practical questions are:

1. Does a downstream conclusion remain stable under perturbed synthetic data?
2. Does the synthetic output preserve the aspects of the observed data that matter for the intended analysis?

## Recommended workflow

1. Start from a complete or intentionally imputed `pandas.DataFrame` (synthesized columns must have no `NaN`s and at least two distinct values).
2. Generate synthetic data with `sydni()`.
3. Compare observed and synthetic marginal distributions (means, SDs, quantiles, category frequencies).
4. Compare dependence structure (pairwise correlations, rank dependence), especially within key subgroups.
5. Refit the downstream analysis on both observed and augmented data.
6. Record where conclusions are stable and where they are fragile across reasonable engine and shrinkage settings.

## Choosing an engine

The five engines target different structural properties and are not interchangeable:

- **`engine="copula"` (core — no extra deps):** Best when preserving broad joint dependence structure and subgroup-aware synthesis matters more than explicit regression formulas.
- **`engine="factor"` (core — no extra deps):** Best when synthesized variables are ordinal/integer-like psychometric item batteries and the scientific target is shared latent structure. *(Unlike R `sydni`, which requires `psych`, `sydnipy`'s `factor` engine uses a self-contained NumPy/SciPy implementation.)*
- **`engine="graphical"` (`[graphical]`):** Best when the scientific target is sparse direct conditional dependence or network-like structure.
- **`engine="bart"` (`[bart]`):** Best when you suspect nonlinearities or interactions and want a flexible tree-based conditional model (`pymc-bart`).
- **`engine="brm"` (`[brm]`):** Best when you want explicit conditional Bayesian regression (`bambi` + `pymc`), mixed outcome families, or measurement-aware block-score donor synthesis.

## Validation checks

At minimum, evaluate:

- row counts and subgroup proportions
- marginal distributions for synthesized variables (and category support for `Categorical`/integer-like columns)
- correlations or rank-dependence structure (plus `within_family_correlation_max_change` and `structural_correlation_error_*` when using `measurement_blocks`)
- downstream model coefficients or predictions (**not** augmented standard errors or p-values)
- sensitivity across `noise_method`, `p`, `f`, `c`, `k`, `between_block_shrink`, and `n_aug`

## Interpretation and reporting guidelines

SYDNI should be interpreted as a **secondary robustness framework**. It does not turn synthetic rows into additional empirical evidence.

### Interpretation rules

1. Treat the original-sample analysis as primary.
2. Treat SYDNI analyses as secondary sensitivity or robustness analyses.
3. If an effect appears in both the original and augmented analyses, that is more reassuring than either analysis alone.
4. If an effect is absent in the original data but appears only after augmentation, interpret it as fragile, suggestive, or exploratory — not confirmatory.
5. Do not use augmentation-only significance as evidence that an effect existed in the population.

### Reporting recommendations

When reporting `sydnipy` results:

1. Report the raw-data analysis first.
2. Report the `sydnipy` analysis alongside it, not in place of it.
3. Report the `sydnipy` version and full settings from `result.meta`: `engine`, `n_aug`, `noise_method`, `p`/`f`/`c`, `predictor_method`, `predictor_k`, `base_sd`, `k`, `between_block_shrink`, `algorithm`, `backend`, and `seed`.
4. Note that `sydnipy` uses Python-native backends (`bambi`+`pymc`, `pymc-bart`, `scikit-learn`, NumPy/SciPy) rather than R's `brms`/Stan, `dbarts`, `huge`, and `psych` where relevant for reproducibility across languages.
5. When possible, report stability across multiple reasonable SYDNI settings rather than a single favorable run.

### Suggested manuscript wording

> SYDNI analyses (via `sydnipy`) were treated as secondary robustness checks alongside the original-sample analyses. Synthetic augmentation was not interpreted as additional empirical evidence, and any effects that appeared only after augmentation were interpreted cautiously.

## Known limitations

- Very small subgroup cells can produce unstable synthetic structure; `build_group_plan()` emits a `UserWarning` when cells fall below `max(10, 2 * n_variables)`.
- Ordinal Likert items should be inspected rather than assumed to behave like continuous measurements (especially under `engine="bart"`, which warns when treating ordinal-like columns numerically).
- Copula synthesis can preserve dependence while smoothing away tail behavior.
- `engine="brm"` depends on model families and predictor structure; variational inference (`"fullrank"` / `"meanfield"`) can be unstable on very small or sparse designs (mirroring the ADVI limits documented in upstream `sydni`).
- `engine="factor"` is sensitive to sparse subgroups when fitting factor models on small ordinal item sets and caps polychoric estimation to variables with `<= 12` unique values (falling back to Pearson above that).
- `engine="graphical"` targets sparse direct conditional dependence and is not a drop-in replacement for dense copula synthesis; `scikit-learn`'s `graphical_lasso` can emit `ConvergenceWarning`s on small or nearly collinear fixtures.
- See [backend_differences.md](backend_differences.md) for backend details and [parity_benchmark.md](parity_benchmark.md) for the end-to-end R-vs-Python parity benchmark on `grit` (including runtime notes for `pymc-bart` without `g++`).
