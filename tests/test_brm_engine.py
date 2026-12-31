"""Unit tests for engine_brm() helpers, priors, donors, and score calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sydnipy.calibration import calibrate_structural_score_correlations
from sydnipy.engines.brm import (
    estimate_intercept_prior,
    estimate_shrinkage_prior,
    guess_family,
    make_brm_role_priors,
    make_brm_structural_residual_donors,
    reconstruct_brm_items_from_leaf_scores,
)
from sydnipy.measurement import make_brm_measurement_plan
from sydnipy.stats import sample_coherent_gaussian_epred_column


def test_guess_family_and_intercept_prior():
    assert guess_family(pd.Series(pd.Categorical(["no", "yes", "no"]))) == "bernoulli"
    assert guess_family(pd.Series(pd.Categorical(["l", "m", "h"], ordered=True))) == "cumulative"
    assert guess_family(pd.Series(pd.Categorical(["a", "b", "c"], ordered=False))) == "categorical"
    assert guess_family(pd.Series([1, 2, 3, 4, 5])) == "cumulative"
    assert guess_family(pd.Series([0, 1, 2, 1, 0, 1])) == "poisson"
    assert guess_family(pd.Series([0, 0, 0, 10, 20, 0, 30])) == "negativebinomial"
    assert guess_family(pd.Series([0.1, 0.5, 0.9])) == "beta"
    assert guess_family(pd.Series([-1.2, 0.4, 3.8])) == "gaussian"

    assert estimate_intercept_prior(pd.Series(pd.Categorical(["no", "yes"]))) is None
    assert estimate_intercept_prior(pd.Series([0, 1, 2]), family="poisson") is None
    g_prior = estimate_intercept_prior(pd.Series([1.0, 2.0, 3.0]), sd_scale=2.0, family="gaussian")
    assert g_prior is not None and g_prior["mu"] == pytest.approx(2.0)


def test_role_priors_and_fallback():
    df = pd.DataFrame({"a2": [1.0, 2.0], "b1": [3.0, 4.0], "z": [5.0, 6.0]})
    priors, meta = make_brm_role_priors(
        data=df,
        within_block_predictors=["a2"],
        between_block_predictors=["b1"],
        covariates=["z"],
        base_sd=10.0,
        shrink_sd=2.0,
        between_block_shrink=0.25,
    )
    assert meta["prior_mode"] == "role_specific"
    assert priors["a2"]["sigma"] == pytest.approx(10.0)
    assert priors["b1"]["sigma"] == pytest.approx(0.5)
    assert priors["z"]["sigma"] == pytest.approx(2.0)

    bad_df = pd.DataFrame({"safe": [1.0, 2.0], "group": pd.Categorical(["a", "b"])})
    _, fb_meta = make_brm_role_priors(
        data=bad_df,
        within_block_predictors=["safe"],
        between_block_predictors=[],
        covariates=["group"],
        base_sd=10.0,
        shrink_sd=2.0,
        between_block_shrink=0.25,
    )
    assert fb_meta["prior_mode"] == "global_fallback"
    assert fb_meta["fallback_terms"] == ["group"]


def test_shrinkage_prior_formula():
    spec = estimate_shrinkage_prior(n_obs=100, n_syn=100, base_sd=10.0, k=2.0)
    assert spec["sigma"] == pytest.approx(2.5)


def test_brm_measurement_plan_ignores_covariate_only_composites():
    comp = {
        "lower": {
            "ses": ["mom", "dad"],
            "hardwork": ["h1", "h2"],
            "ability": ["a1", "a2"],
            "material": ["m1", "m2", "m3"],
        },
        "higher": {"merit": ["hardwork", "ability"]},
    }
    plan = make_brm_measurement_plan(comp, ["h1", "h2", "a1", "a2", "m1", "m2", "m3"])
    assert list(plan.leaf_blocks.keys()) == ["hardwork", "ability", "material"]
    assert plan.family_names == ["merit", "material"]
    assert plan.structural_families["merit"].leaf_blocks == ["hardwork", "ability"]
    assert plan.ignored_composites == ["ses"]


def test_coherent_gaussian_epred_and_residual_donors():
    epred_new = np.array([[4.0, 4.0, 4.0], [8.0, 8.0, 8.0]])
    epred_train = np.array([[4.0, 4.0, 4.0]])
    y_train = np.array([3.0, 4.0, 5.0])
    out = sample_coherent_gaussian_epred_column(
        epred_new=epred_new,
        epred_train=epred_train,
        y_train=y_train,
        template=pd.Series(y_train),
        donor_rows=np.array([2, 1, 0]),
        epred_rows=np.array([0, 1, 0]),
    )
    assert np.array_equal(out.to_numpy(), np.array([5, 5, 3]))

    donors = make_brm_structural_residual_donors(25, 12, ["alpha", "beta", "gamma"], seed=10)
    assert list(donors.keys()) == ["alpha", "beta", "gamma"]
    assert not np.array_equal(donors["alpha"], donors["beta"])


def test_brm_structural_score_calibration_preserves_marginals():
    rng = np.random.default_rng(11)
    n = 800
    x = rng.standard_normal(n)
    raw = pd.DataFrame({"alpha": x, "beta": x + rng.normal(0, 0.1, n), "gamma": rng.standard_normal(n)})
    target = pd.DataFrame(np.eye(3), index=raw.columns, columns=raw.columns)
    cal = calibrate_structural_score_correlations(raw, target, seed=12, calibration_draws=25)
    for col in raw.columns:
        assert np.allclose(np.sort(cal.scores[col].to_numpy()), np.sort(raw[col].to_numpy()))
    assert cal.error < cal.raw_error
    assert cal.max_error < 0.15


def test_two_item_donor_reconstruction_uses_rank_matching():
    data = pd.DataFrame(
        {
            "a1": [1, 2, 4, 5],
            "a2": [1, 2, 4, 5],
            "b1": [1, 3, 5, 7],
            "b2": [2, 4, 6, 8],
            "b3": [3, 5, 7, 9],
        }
    )
    obs_leaf = pd.DataFrame({"alpha": [-2.0, -1.0, 1.0, 2.0], "beta": [-2.0, -1.0, 1.0, 2.0]})
    syn_leaf = pd.DataFrame({"alpha": [2.0, -2.0, 1.0, -1.0], "beta": [2.0, -2.0, 1.0, -1.0]})
    out, donors = reconstruct_brm_items_from_leaf_scores(
        syn_leaf,
        obs_leaf,
        data,
        leaf_blocks={"alpha": ["a1", "a2"], "beta": ["b1", "b2", "b3"]},
        variables=list(data.columns),
        seed=1,
        donor_k=1,
    )
    assert np.array_equal(donors["alpha"], np.array([3, 0, 2, 1]))
    assert np.array_equal(out["a1"].to_numpy(), data["a1"].to_numpy()[donors["alpha"]])
    assert np.array_equal(out["a2"].to_numpy(), data["a2"].to_numpy()[donors["alpha"]])


def test_brm_fails_clearly_when_bambi_missing():
    try:
        import bambi  # noqa: F401
    except ImportError:
        from sydnipy.engines.brm import engine_brm

        df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 3.0, 4.0]})
        with pytest.raises(ImportError, match="bambi|pymc"):
            engine_brm(df, variables=["x", "y"], n_aug=3, seed=1)
    else:
        pytest.skip("bambi is installed; missing-dependency test not applicable.")


def test_brm_engine_live_itemwise_gaussian_smoke():
    pytest.importorskip("pymc")
    pytest.importorskip("bambi")

    from sydnipy.engines.brm import engine_brm

    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "x": rng.standard_normal(30),
            "y": rng.standard_normal(30),
            "z": rng.standard_normal(30),
        }
    )

    with pytest.warns(UserWarning, match="without `measurement_blocks`"):
        out = engine_brm(
            df,
            variables=["x", "y"],
            covariates=["z"],
            n_aug=12,
            families={"x": "gaussian", "y": "gaussian"},
            iter=20,
            warmup=10,
            chains=1,
            cores=1,
            algorithm="meanfield",
            seed=1,
        )
    assert out.data.shape == (12, 3)
    assert list(out.data.columns) == ["x", "y", "z"]
    assert out.data["x"].dtype == float
    assert out.data["y"].dtype == float


def test_brm_engine_live_block_score_donor_smoke():
    pytest.importorskip("pymc")
    pytest.importorskip("bambi")

    from sydnipy.engines.brm import engine_brm

    rng = np.random.default_rng(42)
    n = 40
    lat = rng.standard_normal(n)
    df = pd.DataFrame(
        {
            "a1": np.clip(np.round(3 + lat + rng.normal(0, 0.2, n)), 1, 5).astype(int),
            "a2": np.clip(np.round(3 + lat + rng.normal(0, 0.2, n)), 1, 5).astype(int),
            "z": rng.standard_normal(n),
        }
    )

    out = engine_brm(
        df,
        variables=["a1", "a2"],
        covariates=["z"],
        measurement_blocks={"alpha": ["a1", "a2"]},
        between_block_shrink=0.0,
        predictor_method="full",
        predictor_k=2,
        n_aug=12,
        iter=20,
        warmup=10,
        chains=1,
        cores=1,
        algorithm="meanfield",
        seed=2,
    )
    meta = out.models["all"]
    assert out.data.shape == (12, 3)
    assert meta["measurement_mode"] == "block_score_donor_brm"
    assert meta["donor_settings"]["two_item_method"] == "rank_quantile_leaf_score"
    assert meta["score_calibration_mode"] == "iman_conover_rank_target"
    assert set(out.data["a1"].unique()).issubset(set(df["a1"].unique()))
    assert np.corrcoef(out.data["a1"], out.data["a2"])[0, 1] > 0.5


def test_brm_engine_live_nongaussian_families_and_cscore_blocks():
    pytest.importorskip("pymc")
    pytest.importorskip("bambi")

    from sydnipy.engines.brm import engine_brm

    rng = np.random.default_rng(77)
    n = 60
    z = rng.standard_normal(n)

    cases = [
        (
            "bernoulli",
            pd.DataFrame(
                {
                    "y": pd.Categorical(
                        np.where(z + rng.normal(0, 0.3, n) > 0, "yes", "no"),
                        categories=["no", "yes"],
                    ),
                    "x": z,
                }
            ),
            lambda s: isinstance(s.dtype, pd.CategoricalDtype)
            and list(s.cat.categories) == ["no", "yes"]
            and s.nunique() == 2,
        ),
        (
            "cumulative_int",
            pd.DataFrame(
                {"y": np.clip(np.round(3 + z + rng.normal(0, 0.4, n)), 1, 5).astype(int), "x": z}
            ),
            lambda s: pd.api.types.is_integer_dtype(s.dtype)
            and set(s.unique()).issubset({1, 2, 3, 4, 5})
            and s.nunique() >= 2,
        ),
        (
            "cumulative_cat",
            pd.DataFrame(
                {
                    "y": pd.Categorical(
                        pd.cut(z + rng.normal(0, 0.4, n), 4, labels=["l1", "l2", "l3", "l4"]),
                        categories=["l1", "l2", "l3", "l4"],
                        ordered=True,
                    ),
                    "x": z,
                }
            ),
            lambda s: isinstance(s.dtype, pd.CategoricalDtype)
            and s.cat.ordered is True
            and list(s.cat.categories) == ["l1", "l2", "l3", "l4"]
            and s.nunique() >= 2,
        ),
        (
            "categorical",
            pd.DataFrame(
                {
                    "y": pd.Categorical(
                        rng.choice(["a", "b", "c"], size=n), categories=["a", "b", "c"]
                    ),
                    "x": z,
                }
            ),
            lambda s: isinstance(s.dtype, pd.CategoricalDtype)
            and list(s.cat.categories) == ["a", "b", "c"]
            and s.nunique() >= 2,
        ),
        (
            "poisson",
            pd.DataFrame({"y": rng.poisson(np.exp(0.6 + 0.3 * z)), "x": z}),
            lambda s: pd.api.types.is_integer_dtype(s.dtype) and (s >= 0).all(),
        ),
        (
            "negativebinomial",
            pd.DataFrame({"y": rng.choice([0, 0, 1, 2, 5, 12, 20, 35], size=n), "x": z}),
            lambda s: pd.api.types.is_integer_dtype(s.dtype) and (s >= 0).all(),
        ),
        (
            "beta",
            pd.DataFrame(
                {
                    "y": np.clip(1.0 / (1.0 + np.exp(-(0.5 * z + rng.normal(0, 0.4, n)))), 0.02, 0.98),
                    "x": z,
                }
            ),
            lambda s: pd.api.types.is_float_dtype(s.dtype) and ((s > 0.0) & (s < 1.0)).all(),
        ),
    ]

    for name, df, check in cases:
        out = engine_brm(
            df,
            variables=["y"],
            covariates=["x"],
            n_aug=25,
            iter=20,
            warmup=10,
            chains=1,
            cores=1,
            algorithm="meanfield",
            seed=11,
        )
        assert out.data.shape == (25, 2), name
        assert check(out.data["y"]), f"Check failed for {name}: {out.data['y'].value_counts().to_dict()}"

    # cscore-style higher-order block-score donor path
    la = rng.standard_normal(n)
    lb = 0.5 * la + rng.normal(0, 0.8, n)
    hdf = pd.DataFrame(
        {
            "h1": np.clip(np.round(3 + la + rng.normal(0, 0.3, n)), 1, 5).astype(int),
            "h2": np.clip(np.round(3 + la + rng.normal(0, 0.3, n)), 1, 5).astype(int),
            "a1": np.clip(np.round(3 + la + rng.normal(0, 0.3, n)), 1, 5).astype(int),
            "a2": np.clip(np.round(3 + la + rng.normal(0, 0.3, n)), 1, 5).astype(int),
            "m1": np.clip(np.round(3 + lb + rng.normal(0, 0.3, n)), 1, 5).astype(int),
            "m2": np.clip(np.round(3 + lb + rng.normal(0, 0.3, n)), 1, 5).astype(int),
            "m3": np.clip(np.round(3 + lb + rng.normal(0, 0.3, n)), 1, 5).astype(int),
            "mom": rng.standard_normal(n),
            "dad": rng.standard_normal(n),
        }
    )
    comp = {
        "lower": {
            "ses": ["mom", "dad"],
            "hardwork": ["h1", "h2"],
            "ability": ["a1", "a2"],
            "material": ["m1", "m2", "m3"],
        },
        "higher": {"merit": ["hardwork", "ability"]},
    }
    out_h = engine_brm(
        hdf,
        variables=["h1", "h2", "a1", "a2", "m1", "m2", "m3"],
        covariates=["mom", "dad"],
        measurement_blocks=comp,
        between_block_shrink=0.3,
        predictor_method="full",
        predictor_k=1,
        n_aug=16,
        iter=20,
        warmup=10,
        chains=1,
        cores=1,
        algorithm="meanfield",
        seed=2,
    )
    assert out_h.data.shape == (16, 9)
    assert list(out_h.models["all"]["structural_families"].keys()) == ["merit", "material"]
    assert out_h.models["all"]["ignored_composites"] == ["ses"]
