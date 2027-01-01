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


def test_polychoric_quadrature_matches_reference_and_fallback_rng_is_independent():
    from scipy.optimize import minimize_scalar
    from scipy.stats import multivariate_normal, norm

    from sydnipy.engines.factor import _polychoric_pair

    rng = np.random.default_rng(123)
    n = 300
    for target_rho in (-0.65, 0.0, 0.7):
        z = rng.multivariate_normal([0.0, 0.0], [[1.0, target_rho], [target_rho, 1.0]], size=n)
        x = np.digitize(z[:, 0], [-1.0, -0.2, 0.5, 1.2]) + 1
        y = np.digitize(z[:, 1], [-0.9, -0.1, 0.6, 1.1]) + 1
        fast = _polychoric_pair(x.astype(float), y.astype(float))

        # Reference via exact scipy.stats.multivariate_normal.cdf
        ux, xi = np.unique(x, return_inverse=True)
        uy, yi = np.unique(y, return_inverse=True)
        nx, ny = ux.size, uy.size
        tab = np.zeros((nx, ny), dtype=float)
        np.add.at(tab, (xi, yi), 1.0)
        tot = float(tab.sum())
        tx = np.concatenate(([-np.inf], norm.ppf(np.clip(np.cumsum(tab.sum(axis=1))[:-1] / tot, 1e-6, 1 - 1e-6)), [np.inf]))
        ty = np.concatenate(([-np.inf], norm.ppf(np.clip(np.cumsum(tab.sum(axis=0))[:-1] / tot, 1e-6, 1 - 1e-6)), [np.inf]))

        def nll(rho: float, _nx: int = nx, _ny: int = ny, _tx: np.ndarray = tx, _ty: np.ndarray = ty, _tab: np.ndarray = tab) -> float:
            g = np.zeros((_nx + 1, _ny + 1), dtype=float)
            for ii in range(1, _nx + 1):
                for jj in range(1, _ny + 1):
                    a, b = float(_tx[ii]), float(_ty[jj])
                    if np.isinf(a) and np.isinf(b):
                        g[ii, jj] = 1.0
                    elif np.isinf(a):
                        g[ii, jj] = float(norm.cdf(b))
                    elif np.isinf(b):
                        g[ii, jj] = float(norm.cdf(a))
                    else:
                        g[ii, jj] = float(multivariate_normal.cdf([a, b], [0.0, 0.0], [[1.0, rho], [rho, 1.0]]))
            p = np.clip(g[1:, 1:] - g[:-1, 1:] - g[1:, :-1] + g[:-1, :-1], 1e-12, 1.0)
            return float(-np.sum(_tab * np.log(p)))

        ref = float(minimize_scalar(nll, bounds=(-0.995, 0.995), method="bounded").x)
        assert abs(fast - ref) < 1e-4

    # Fallback path must not reuse the identical uniform vector across items
    fb_df = pd.DataFrame(
        {
            "a": np.tile(np.arange(1, 6), 10),
            "b": np.tile(np.arange(1, 6), 10),
            "c": np.tile(np.arange(1, 6), 10),
        }
    )
    # Trigger fallback by passing n_factors impossible to beat? Instead use single active item + constant?
    # Better: monkeypatch _fit_minres_fa to raise so fallback runs on all 3 active items.
    from unittest.mock import patch

    with patch("sydnipy.engines.factor._fit_minres_fa", side_effect=RuntimeError("boom")):
        import pytest

        with pytest.warns(UserWarning, match="fell back to empirical"):
            out = engine_factor(fb_df, variables=["a", "b", "c"], n_aug=50, seed=7)
    assert out.models["all"]["fallback"] is True
    assert not out.data["a"].equals(out.data["b"])
    assert not out.data["b"].equals(out.data["c"])
