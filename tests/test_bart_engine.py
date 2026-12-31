"""Unit tests for engine_bart() (missing-dep + mocked-logic parity)."""

from __future__ import annotations

import pandas as pd
import pytest

from sydnipy.validation import classify_bart_targets


def test_bart_target_classification():
    df = pd.DataFrame(
        {
            "bin_num": [0, 1, 0, 1, 0, 1],
            "bin_cat": pd.Categorical(["a", "b", "a", "b", "a", "b"]),
            "ord_num": [1, 2, 3, 4, 5, 3],
            "ord_cat": pd.Categorical(["l", "m", "h", "l", "m", "h"], ordered=True),
            "cont": [1.2, 2.5, 3.7, 4.1, 5.9, 6.2],
        }
    )
    info = classify_bart_targets(df, list(df.columns))
    assert info.kinds["bin_num"] == "binary"
    assert info.kinds["bin_cat"] == "binary"
    assert info.kinds["ord_num"] == "ordinal_approx"
    assert info.kinds["ord_cat"] == "ordinal_approx"
    assert info.kinds["cont"] == "continuous"
    assert info.numeric_ordinal == ["ord_num"]


def test_bart_fails_clearly_when_pymc_bart_missing():
    try:
        import pymc_bart  # noqa: F401
    except ImportError:
        from sydnipy.engines.bart import engine_bart

        df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 3.0, 4.0]})
        with pytest.raises(ImportError, match="pymc"):
            engine_bart(df, variables=["x", "y"], n_aug=3, seed=1)
    else:
        pytest.skip("pymc-bart is installed; missing-dependency test not applicable.")


def test_bart_engine_live_smoke_and_measurement_blocks():
    pytest.importorskip("pymc")
    pytest.importorskip("pymc_bart")
    import numpy as np

    from sydnipy.engines.bart import engine_bart

    rng = np.random.default_rng(41)
    n = 40
    lat = rng.standard_normal(n)
    df = pd.DataFrame(
        {
            "a1": lat + rng.normal(0, 0.3, n),
            "a2": lat + rng.normal(0, 0.3, n),
            "b1": 0.5 * lat + rng.normal(0, 0.8, n),
            "g": np.repeat(["x", "y"], n // 2),
        }
    )

    res = engine_bart(
        df,
        variables=["a1", "a2", "b1"],
        covariates=["g"],
        measurement_blocks={"alpha": ["a1", "a2"], "beta": ["b1"]},
        between_block_shrink=0.2,
        predictor_method="full",
        predictor_k=2,
        n_aug=16,
        engine_control={"num_trees": 5, "num_burn": 10, "num_draws": 10},
        seed=6,
    )
    assert res.data.shape == (16, 4)
    assert list(res.data.columns) == ["a1", "a2", "b1", "g"]
    assert res.models["all"]["measurement_mode"] == "block_bundle_calibrated_bart"
    assert res.models["all"]["within_family_correlation_max_change"] < 1e-12
    assert (
        res.models["all"]["structural_correlation_error_calibrated"]
        <= res.models["all"]["structural_correlation_error_raw"]
    )
    assert res.models["a1"]["predictor_roles"]["within_block_predictors"] == ["a2"]
    assert res.models["a1"]["predictor_roles"]["between_block_predictors"] == []


def test_bart_engine_live_mixed_binary_and_ordinal_targets():
    pytest.importorskip("pymc")
    pytest.importorskip("pymc_bart")
    import numpy as np

    from sydnipy.engines.bart import engine_bart

    rng = np.random.default_rng(77)
    n = 60
    z = rng.standard_normal(n)
    bdf = pd.DataFrame(
        {
            "bin_num": (z + rng.normal(0, 0.3, n) > 0).astype(int),
            "bin_cat": pd.Categorical(
                np.where(z + rng.normal(0, 0.3, n) > 0, "yes", "no"),
                categories=["no", "yes"],
            ),
            "ord_num": np.clip(np.round(3 + z + rng.normal(0, 0.4, n)), 1, 5).astype(int),
            "ord_cat": pd.Categorical(
                pd.cut(z + rng.normal(0, 0.4, n), 4, labels=["l1", "l2", "l3", "l4"]),
                categories=["l1", "l2", "l3", "l4"],
                ordered=True,
            ),
            "cont": z,
        }
    )

    out = engine_bart(
        bdf,
        variables=["bin_num", "bin_cat", "ord_num", "ord_cat", "cont"],
        n_aug=30,
        engine_control={"num_trees": 5, "num_burn": 10, "num_draws": 10},
        seed=3,
    )
    assert out.data.shape == (30, 5)
    assert set(out.data["bin_num"].unique()) == {0, 1}
    assert isinstance(out.data["bin_cat"].dtype, pd.CategoricalDtype)
    assert set(out.data["bin_cat"].unique()) == {"no", "yes"}
    assert out.data["ord_num"].nunique() >= 2
    assert set(out.data["ord_num"].unique()).issubset({1, 2, 3, 4, 5})
    assert isinstance(out.data["ord_cat"].dtype, pd.CategoricalDtype)
    assert out.data["ord_cat"].cat.ordered is True
    assert out.data["ord_cat"].nunique() >= 2
    assert pd.api.types.is_float_dtype(out.data["cont"].dtype)
