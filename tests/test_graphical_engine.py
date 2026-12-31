"""Tests for engine_graphical()."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sydnipy import sydni

sklearn_available = pytest.importorskip if False else None


def _make_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x1": [1, 2, 3, 4, 5, 2, 3, 4, 2, 5],
            "x2": [5, 4, 3, 2, 1, 4, 3, 2, 4, 1],
            "x3": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "x4": [1.2, 2.4, 3.1, 1.8, 2.7, 3.5, 2.2, 1.1, 2.0, 2.9],
            "g1": ["a", "a", "b", "b", "a", "a", "b", "b", "a", "b"],
            "g2": [1, 1, 1, 1, 2, 2, 2, 2, 1, 2],
        }
    )


def test_graphical_engine_subgroups_and_measurement_blocks():
    pytest.importorskip("sklearn")
    from sydnipy.engines.graphical import engine_graphical

    dat = _make_fixture()
    res = engine_graphical(dat, variables=["x1", "x2", "x3", "x4"], covariates=["g1", "g2"], n_aug=8, seed=1)
    assert len(res.data) == 8
    assert set(zip(res.data["g1"], res.data["g2"], strict=True)) == set(
        zip(dat["g1"], dat["g2"], strict=True)
    )

    rng = np.random.default_rng(31)
    n = 120
    la = rng.standard_normal(n)
    lb = 0.6 * la + rng.normal(0, 0.8, n)
    bdat = pd.DataFrame(
        {
            "a1": pd.cut(la + rng.normal(0, 0.3, n), 5, labels=False) + 1,
            "a2": pd.cut(la + rng.normal(0, 0.3, n), 5, labels=False) + 1,
            "a3": pd.cut(la + rng.normal(0, 0.3, n), 5, labels=False) + 1,
            "b1": pd.cut(lb + rng.normal(0, 0.3, n), 5, labels=False) + 1,
            "b2": pd.cut(lb + rng.normal(0, 0.3, n), 5, labels=False) + 1,
            "b3": pd.cut(lb + rng.normal(0, 0.3, n), 5, labels=False) + 1,
            "g": np.repeat(["x", "y"], n // 2),
        }
    )
    out = sydni(
        bdat,
        variables=["a1", "a2", "a3", "b1", "b2", "b3"],
        covariates=["g"],
        engine="graphical",
        measurement_blocks={"alpha": ["a1", "a2", "a3"], "beta": ["b1", "b2", "b3"]},
        between_block_shrink=0.2,
        engine_control={"transform": "scale", "selection": "fixed_lambda", "lambda_fixed": 0.01},
        n_aug=40,
        seed=5,
    )
    assert len(out.data) == 40
    assert out.models["all"]["measurement_mode"] == "block_graphical_calibrated"
    assert out.models["all"]["within_family_correlation_max_change"] < 1e-12
    assert out.models["all"]["structural_correlation_error_calibrated"] <= out.models["all"]["structural_correlation_error_raw"]
    assert abs(out.models["x"]["correlation"].loc["a1", "a2"]) > abs(out.models["x"]["correlation"].loc["a1", "b1"])


def test_graphical_fallback_metadata():
    pytest.importorskip("sklearn")
    from sydnipy.engines.graphical import engine_graphical

    df = pd.DataFrame({"a1": np.tile(np.arange(1, 6), 10), "a2": np.full(50, 3)})
    res = engine_graphical(
        df,
        variables=["a1", "a2"],
        measurement_blocks={"alpha": ["a1", "a2"]},
        n_aug=10,
        engine_control={"transform": "scale"},
        seed=10,
    )
    assert res.models["all"]["fallback"] is True
    assert res.models["all"]["measurement_mode"] == "block_graphical_calibrated"
