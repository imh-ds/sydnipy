"""Tests for inject_noise(), add_noise(), and normalized_mi_scores()."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sydnipy import add_noise, inject_noise
from sydnipy.mi import normalized_mi_scores
from sydnipy.noise import compute_c_for_f, compute_c_for_p


def test_discrete_integer_noise_uses_minus1_0_plus1():
    x = np.arange(1, 101)
    y = inject_noise(x, method="discrete", c=0.5, seed=1)
    assert np.all(np.isin(y - x, [-1, 0, 1]))


def test_random_noise_honors_user_supplied_r_through_add_noise():
    df = pd.DataFrame({"a": np.full(200, 10.0)})
    y = add_noise(df, variables=["a"], method="random", r=3, round_int=False, seed=2)
    assert (y["a"] >= 7).all()
    assert (y["a"] <= 13).all()


def test_continuous_auto_noise_controls_remain_float():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(200)
    y = inject_noise(x, method="gaussian", c="auto", f=0.25, round_int=False, seed=4)
    assert y.dtype == float
    assert len(y) == len(x)


def test_inject_noise_ignores_na_when_computing_sd():
    rng = np.random.default_rng(123)
    x = np.concatenate([rng.normal(0.0, 100.0, size=200), [np.nan]])
    y = inject_noise(x, method="gaussian", c="auto", f=0.25, round_int=False, seed=5)
    diff = y - x
    diff_sd = float(np.nanstd(diff, ddof=1))
    assert diff_sd > 20.0


def test_inject_noise_preserves_ordered_and_unordered_categoricals():
    ord_s = pd.Series(
        pd.Categorical(["low", "mid", "high"] * 10, categories=["low", "mid", "high"], ordered=True)
    )
    out_ord = inject_noise(ord_s, method="discrete", p=0.5, seed=10)
    assert isinstance(out_ord.dtype, pd.CategoricalDtype)
    assert out_ord.cat.ordered is True
    assert list(out_ord.cat.categories) == ["low", "mid", "high"]

    unord_s = pd.Series(
        pd.Categorical(["A", "B", "C"] * 10, categories=["A", "B", "C"], ordered=False)
    )
    out_unord = inject_noise(unord_s, method="discrete", p=0.5, seed=11)
    assert isinstance(out_unord.dtype, pd.CategoricalDtype)
    assert out_unord.cat.ordered is False
    assert list(out_unord.cat.categories) == ["A", "B", "C"]


def test_compute_c_validation():
    assert compute_c_for_p(np.array([1, 2, 3]), 0.4) == pytest.approx(0.4)
    assert compute_c_for_f(0.25) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        compute_c_for_p(np.array([1, 2]), 1.0)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        compute_c_for_f(0.0)


def test_normalized_mi_scores_returns_zero_for_constant_columns():
    df = pd.DataFrame({"a": [1] * 10, "b": [1] * 10})
    scores = normalized_mi_scores("a", df, ["a", "b"])
    assert scores == {"b": 0.0}


def test_inject_noise_validates_numeric_c():
    x = np.array([1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        inject_noise(x, method="discrete", c=1.0, seed=1)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        inject_noise(x, method="discrete", c=0.0, seed=1)
    with pytest.raises(ValueError, match="greater than 0"):
        inject_noise(x.astype(float), method="gaussian", c=0.0, seed=1)
    with pytest.raises(ValueError, match="greater than 0"):
        inject_noise(x.astype(float), method="truncnormal", c=-0.2, seed=1)
