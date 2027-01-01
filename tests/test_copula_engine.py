"""Tests for engine_copula() and bundle calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sydnipy import engine_copula
from sydnipy.calibration import calibrate_measurement_structural_bundles
from sydnipy.measurement import make_measurement_score_plan
from sydnipy.stats import simulate_gaussian_copula


def _cronbach_alpha(df: pd.DataFrame) -> float:
    p = df.shape[1]
    item_vars = df.var(axis=0, ddof=1).sum()
    total_var = df.sum(axis=1).var(ddof=1)
    return float((p / (p - 1)) * (1.0 - item_vars / total_var))


def test_copula_preserves_row_count_and_covariates():
    df = pd.DataFrame(
        {
            "x": np.tile(np.arange(1, 6), 20),
            "y": np.tile(np.arange(5, 0, -1), 20),
            "g": np.repeat(["A", "B"], 50),
        }
    )
    out = engine_copula(df, variables=["x", "y"], covariates=["g"], n_aug=40, seed=42)
    assert len(out.data) == 40
    assert list(out.data.columns) == ["x", "y", "g"]
    assert (out.data["x"] >= df["x"].min()).all()
    assert (out.data["x"] <= df["x"].max()).all()


def test_copula_keeps_integer_like_variables_integer():
    df = pd.DataFrame({"x": np.tile(np.arange(1, 6), 20), "y": np.tile(np.arange(2, 7), 20)})
    out = engine_copula(df, variables=["x", "y"], n_aug=30, seed=7)
    assert pd.api.types.is_integer_dtype(out.data["x"].dtype)
    assert pd.api.types.is_integer_dtype(out.data["y"].dtype)
    assert out.models["all"]["measurement_mode"] is None


def test_explicit_shrinkage_without_blocks_creates_singletons():
    rng = np.random.default_rng(40)
    n = 180
    x = rng.standard_normal(n)
    df = pd.DataFrame(
        {
            "x": x,
            "y": 0.7 * x + rng.normal(0, 0.7, n),
            "z": -0.4 * x + rng.normal(0, 0.9, n),
        }
    )
    out = engine_copula(df, variables=list(df.columns), between_block_shrink=0.35, n_aug=120, seed=41)
    meta = out.models["all"]
    assert meta["measurement_mode"] == "singleton_copula_calibrated"
    assert meta["measurement_blocks_source"] == "implicit_singletons"
    assert meta["shrinkage_scope"] == "all_synthesized_variables"
    assert list(meta["measurement_blocks"].keys()) == list(df.columns)
    assert all(len(v) == 1 for v in meta["measurement_blocks"].values())
    tgt = meta["structural_correlation_target"].to_numpy()
    obs = meta["structural_correlation_observed"].to_numpy()
    off = ~np.eye(3, dtype=bool)
    assert np.allclose(tgt[off], 0.35 * obs[off], atol=1e-8)
    assert meta["structural_correlation_error_calibrated"] <= meta["structural_correlation_error_raw"]
    assert meta["structural_correlation_max_error_calibrated"] <= meta["structural_correlation_max_error_raw"]


def test_singleton_copula_zero_and_one_targets():
    rng = np.random.default_rng(42)
    n = 140
    x = rng.standard_normal(n)
    df = pd.DataFrame(
        {
            "x": x,
            "y": 0.6 * x + rng.normal(0, 0.8, n),
            "z": -0.5 * x + rng.normal(0, 0.8, n),
        }
    )
    zero = engine_copula(df, variables=list(df.columns), between_block_shrink=0.0, n_aug=80, seed=43)
    one = engine_copula(df, variables=list(df.columns), between_block_shrink=1.0, n_aug=80, seed=43)
    zt = zero.models["all"]["structural_correlation_target"].to_numpy()
    off = ~np.eye(3, dtype=bool)
    assert np.max(np.abs(zt[off])) < 1e-8
    assert np.allclose(
        one.models["all"]["structural_correlation_target"].to_numpy(),
        one.models["all"]["structural_correlation_observed"].to_numpy(),
        atol=1e-8,
    )


def test_partial_blocks_add_singletons_and_preserve_alpha():
    rng = np.random.default_rng(44)
    n = 160
    lat = rng.standard_normal(n)
    df = pd.DataFrame(
        {
            "a1": lat + rng.normal(0, 0.3, n),
            "a2": lat + rng.normal(0, 0.3, n),
            "x": 0.5 * lat + rng.normal(0, 0.8, n),
            "y": rng.standard_normal(n),
        }
    )
    out = engine_copula(
        df,
        variables=list(df.columns),
        measurement_blocks={"alpha": ["a1", "a2"]},
        between_block_shrink=0.25,
        n_aug=100,
        seed=45,
    )
    meta = out.models["all"]
    assert list(meta["measurement_blocks"].keys()) == ["alpha", "x", "y"]
    assert meta["measurement_mode"] == "block_copula_calibrated"
    assert meta["within_family_correlation_max_change"] < 1e-12


def test_bundle_calibration_preserves_reliability_exactly():
    rng = np.random.default_rng(110)
    n = 300
    z1 = rng.standard_normal(n)
    z2 = 0.8 * z1 + rng.normal(0, 0.5, n)
    z3 = -0.6 * z1 + rng.normal(0, 0.7, n)
    df = pd.DataFrame(
        {
            "a1": z1 + rng.normal(0, 0.35, n),
            "a2": z1 + rng.normal(0, 0.35, n),
            "b1": z2 + rng.normal(0, 0.35, n),
            "b2": z2 + rng.normal(0, 0.35, n),
            "b3": z2 + rng.normal(0, 0.35, n),
            "c1": z3 + rng.normal(0, 0.35, n),
            "c2": z3 + rng.normal(0, 0.35, n),
        }
    )
    plan = make_measurement_score_plan(
        {"alpha": ["a1", "a2"], "beta": ["b1", "b2", "b3"], "gamma": ["c1", "c2"]},
        list(df.columns),
    )
    target = pd.DataFrame(np.eye(3), index=plan.family_names, columns=plan.family_names)
    res = calibrate_measurement_structural_bundles(df, plan, target, seed=22, calibration_draws=25)
    for fam_name in plan.family_names:
        fvars = plan.structural_families[fam_name].variables
        assert np.isclose(_cronbach_alpha(df[fvars]), _cronbach_alpha(res.data[fvars]), atol=1e-12)
        assert np.allclose(df[fvars].corr().to_numpy(), res.data[fvars].corr().to_numpy(), atol=1e-12)
    assert res.diagnostics["max_error"] < 0.15
    assert res.diagnostics["error"] <= res.diagnostics["error_raw"]
    assert res.diagnostics["within_family_correlation_max_change"] < 1e-12


def test_copula_honors_f_and_categorical_columns():
    rng = np.random.default_rng(21)
    df = pd.DataFrame({"x": rng.normal(0, 10, 120), "y": rng.normal(0, 10, 120)})
    low = engine_copula(df, variables=["x", "y"], noise_method="gaussian", f=0.01, n_aug=80, round_int=False, seed=99)
    high = engine_copula(df, variables=["x", "y"], noise_method="gaussian", f=0.9, n_aug=80, round_int=False, seed=99)
    assert not low.data.equals(high.data)

    cat_df = pd.DataFrame(
        {
            "ord": pd.Categorical(["low", "mid", "high"] * 20, categories=["low", "mid", "high"], ordered=True),
            "grp": pd.Categorical(["A"] * 30 + ["B"] * 30, categories=["A", "B"]),
            "num": np.arange(1, 61) * 0.5,
        }
    )
    out = engine_copula(cat_df, variables=["ord", "grp", "num"], n_aug=30, seed=5)
    assert len(out.data) == 30
    assert out.data["ord"].cat.ordered is True
    assert list(out.data["ord"].cat.categories) == ["low", "mid", "high"]
    assert isinstance(out.data["grp"].dtype, pd.CategoricalDtype)
    assert list(out.data["grp"].cat.categories) == ["A", "B"]


def test_copula_seed_does_not_mutate_global_rng():
    rng = np.random.default_rng(18)
    df = pd.DataFrame({"x": rng.standard_normal(100), "y": rng.standard_normal(100)})
    np.random.seed(101)
    before = np.random.get_state()[1].copy()
    a = engine_copula(df, variables=["x", "y"], n_aug=50, noise_method="gaussian", c=0.3, seed=42)
    after = np.random.get_state()[1].copy()
    b = engine_copula(df, variables=["x", "y"], n_aug=50, noise_method="gaussian", c=0.3, seed=42)
    diff = engine_copula(df, variables=["x", "y"], n_aug=50, noise_method="gaussian", c=0.3, seed=43)
    assert np.array_equal(before, after)
    pd.testing.assert_frame_equal(a.data, b.data)
    assert not a.data.equals(diff.data)


def test_copula_validation_and_nearly_singular_sigma():
    df = pd.DataFrame({"x": np.arange(30, dtype=float), "y": np.arange(30, dtype=float)})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        engine_copula(df, variables=["x", "y"], between_block_shrink=1.2, n_aug=10, seed=1)

    sigma = np.array([[1.0, 0.9999, 0.9998], [0.9999, 1.0, 0.9997], [0.9998, 0.9997, 1.0]])
    draws = simulate_gaussian_copula(10, sigma, rng=np.random.default_rng(1))
    assert draws.shape == (10, 3)
    assert (draws >= 0.0).all() and (draws <= 1.0).all()


def test_reconstruct_column_preserves_nan():
    from sydnipy.stats import reconstruct_column

    int_tmpl = pd.Series([1, 2, 3, 4, 5])
    out_int = reconstruct_column(np.array([1.2, np.nan, 4.8]), int_tmpl)
    assert str(out_int.dtype) == "Int64"
    assert out_int.iloc[0] == 1 and pd.isna(out_int.iloc[1]) and out_int.iloc[2] == 5

    cat_tmpl = pd.Series(pd.Categorical(["low", "mid", "high"], categories=["low", "mid", "high"], ordered=True))
    out_cat = reconstruct_column(np.array([1.0, np.nan, 3.0]), cat_tmpl)
    assert isinstance(out_cat.dtype, pd.CategoricalDtype)
    assert out_cat.iloc[0] == "low" and pd.isna(out_cat.iloc[1]) and out_cat.iloc[2] == "high"
