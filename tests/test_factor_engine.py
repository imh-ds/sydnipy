"""Tests for pure NumPy/SciPy engine_factor()."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sydnipy import sydni
from sydnipy.engines.factor import engine_factor


def test_factor_subgroups_by_covariates():
    dat = pd.DataFrame(
        {
            "x1": [1, 2, 3, 4, 5, 2, 3, 4, 2, 5],
            "x2": [5, 4, 3, 2, 1, 4, 3, 2, 4, 1],
            "x3": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "g1": ["a", "a", "b", "b", "a", "a", "b", "b", "a", "b"],
            "g2": [1, 1, 1, 1, 2, 2, 2, 2, 1, 2],
        }
    )
    res = engine_factor(
        dat,
        variables=["x1", "x2", "x3"],
        covariates=["g1", "g2"],
        n_aug=8,
        engine_control={"n_factors": 1},
        seed=1,
    )
    assert len(res.data) == 8
    assert set(zip(res.data["g1"], res.data["g2"], strict=True)) == set(
        zip(dat["g1"], dat["g2"], strict=True)
    )


def test_measurement_aware_factor_preserves_reliability_and_hierarchy():
    rng = np.random.default_rng(12)
    n = 120
    la = rng.standard_normal(n)
    lb = 0.6 * la + rng.normal(0, 0.8, n)
    dat = pd.DataFrame(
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
    res = sydni(
        dat,
        variables=["a1", "a2", "a3", "b1", "b2", "b3"],
        covariates=["g"],
        engine="factor",
        measurement_blocks={"alpha": ["a1", "a2", "a3"], "beta": ["b1", "b2", "b3"]},
        between_block_shrink=0.2,
        n_aug=40,
        seed=4,
    )
    meta = res.models["all"]
    assert len(res.data) == 40
    assert meta["measurement_mode"] == "block_one_factor_calibrated"
    assert meta["score_calibration_mode"] == "iman_conover_family_bundle"
    assert meta["within_family_correlation_max_change"] < 1e-12
    assert meta["structural_correlation_error_calibrated"] <= meta["structural_correlation_error_raw"]
    assert set(res.data["a1"].unique()).issubset(set(dat["a1"].unique()))

    # cscore-style higher-order block test
    comp = {
        "lower": {
            "ses": ["g"],
            "alpha": ["a1", "a2", "a3"],
            "beta_l1": ["b1", "b2"],
            "beta_l2": ["b3"],
        },
        "higher": {"beta_all": ["beta_l1", "beta_l2"]},
    }
    res_h = engine_factor(
        dat,
        variables=["a1", "a2", "a3", "b1", "b2", "b3"],
        covariates=["g"],
        measurement_blocks=comp,
        engine_control={"correlation_method": "pearson"},
        n_aug=20,
        seed=8,
    )
    assert list(res_h.models["all"]["measurement_blocks"].keys()) == ["alpha", "beta_all"]
    assert res_h.models["all"]["ignored_composites"] == ["ses"]
