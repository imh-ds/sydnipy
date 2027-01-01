"""Tests for the sydni() orchestrator API and bundled grit dataset."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from sydnipy import EngineResult, load_grit, sydni
from sydnipy.retention import compute_auto_shrinkage, resolve_between_block_shrink


def test_load_grit_shape_and_sydni_smoke():
    grit = load_grit()
    assert grit.shape == (500, 63)
    complete = grit.dropna()
    out = sydni(
        data=complete,
        variables=["a1", "a2", "a3", "a4", "a5"],
        covariates=["gs1", "gs2"],
        n_aug=60,
        engine="copula",
        seed=123,
    )
    assert len(out.data) == 60
    assert out["data"].equals(out.data)
    assert "data" not in out.meta
    assert out.meta["input_summary"]["n_obs"] == len(complete)


def test_validation_errors():
    df = pd.DataFrame({"a": np.arange(1, 11), "b": np.arange(11, 21)})
    with pytest.raises(ValueError, match="both synthesized and treated as covariates"):
        sydni(df, variables=["a", "b"], covariates=["b"], engine="copula", n_aug=5)

    with pytest.raises(ValueError, match="Specify only one"):
        sydni(df, variables=["a", "b"], engine="copula", n_aug=10, prop_aug=0.5)

    na_df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="must not contain missing values: a"):
        sydni(na_df, variables=["a", "b"], engine="copula", n_aug=4)

    bad_df = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "z", "w"]})
    with pytest.raises(ValueError, match="Unsupported synthesized column types"):
        sydni(bad_df, variables=["a", "b"], engine="copula", n_aug=4)


def test_prop_aug_and_default_n_aug():
    df = pd.DataFrame({"a": np.tile(np.arange(1, 6), 10), "b": np.tile(np.arange(1, 6), 10)})
    out_prop = sydni(df, variables=["a", "b"], engine="copula", prop_aug=0.5, seed=1)
    assert len(out_prop.data) == 25

    out_def = sydni(df, variables=["a", "b"], engine="copula", seed=1)
    assert len(out_def.data) == len(df)
    assert out_def.meta["n_aug"] == len(df)


def test_auto_shrinkage_math():
    assert compute_auto_shrinkage(100, 60) == pytest.approx(0.625)
    assert compute_auto_shrinkage(150, 75) == pytest.approx(2 / 3)
    val, src = resolve_between_block_shrink("auto", 100, 60)
    assert val == pytest.approx(0.625)
    assert src == "auto_effective_augmentation"


def test_measurement_blocks_default_to_auto_shrinkage_and_f_forwarded():
    df = pd.DataFrame({"a": np.arange(20, dtype=float), "b": np.arange(20, 0, -1, dtype=float)})
    captured: dict = {}

    def fake_copula(**kwargs):
        captured.update(kwargs)
        return EngineResult(models={"all": {}}, data=kwargs["data"].iloc[: kwargs["n_aug"]].copy())

    with patch("sydnipy.api.engine_copula", side_effect=fake_copula):
        out = sydni(
            df,
            variables=["a", "b"],
            engine="copula",
            measurement_blocks={"alpha": ["a", "b"]},
            f=0.12,
            n_aug=10,
            seed=1,
        )

    assert captured["f"] == pytest.approx(0.12)
    assert captured["between_block_shrink"] == pytest.approx(2 / 3)
    assert out.meta["between_block_shrink"] == pytest.approx(2 / 3)
    assert out.meta["shrinkage_source"] == "auto_effective_augmentation"


def test_target_retention_and_largest_group_balancing():
    df = pd.DataFrame(
        {
            "x": np.arange(1, 101, dtype=float),
            "y": np.arange(100, 0, -1, dtype=float),
            "gender": pd.Categorical(["woman"] * 80 + ["man"] * 20),
        }
    )
    captured: dict = {}

    def fake_copula(**kwargs):
        captured.update(kwargs)
        n = kwargs["n_aug"]
        idx = np.arange(n) % len(kwargs["data"])
        return EngineResult(models={"all": {}}, data=kwargs["data"].iloc[idx].reset_index(drop=True))

    with patch("sydnipy.api.engine_copula", side_effect=fake_copula):
        out = sydni(
            df,
            variables=["x", "y"],
            covariates=["gender"],
            engine="copula",
            n_aug=60,
            retain_by="gender",
            retain_value="man",
            seed=12,
        )
    assert len(out.data) == 60
    assert (out.data["gender"] == "man").all()
    assert captured["n_aug"] > 60
    assert captured["effective_n_aug"] == 60
    assert out.meta["between_block_shrink"] == pytest.approx(0.625)
    assert out.models["all"]["score_calibration_mode"] == "iman_conover_family_bundle_post_retention"

    with patch("sydnipy.api.engine_copula", side_effect=fake_copula):
        bal = sydni(
            df,
            variables=["x", "y"],
            covariates=["gender"],
            engine="copula",
            balance_by="gender",
            balance_value="man",
            seed=13,
        )
    assert len(bal.data) == 60
    assert (bal.data["gender"] == "man").all()
    assert bal.meta["retention_mode"] == "balance_largest_group"
    assert bal.meta["between_block_shrink"] == pytest.approx(0.625)


def test_retention_requires_declared_covariates():
    df = pd.DataFrame({"x": np.arange(1, 11), "gender": ["woman", "man"] * 5})
    with pytest.raises(ValueError, match="supplied in `covariates`"):
        sydni(df, variables=["x"], engine="copula", n_aug=4, retain_by="gender", retain_value="man")
    with pytest.raises(ValueError, match="single target-group value"):
        sydni(
            df,
            variables=["x"],
            covariates=["gender"],
            engine="copula",
            n_aug=4,
            retain_by="gender",
            retain_value=["man", "woman"],
        )


def test_sydni_singleton_copula_without_blocks():
    rng = np.random.default_rng(47)
    x = rng.standard_normal(100)
    df = pd.DataFrame(
        {"x": x, "y": 0.6 * x + rng.normal(0, 0.8, 100), "z": rng.standard_normal(100)}
    )
    out = sydni(df, variables=list(df.columns), engine="copula", between_block_shrink=0.4, n_aug=40, seed=48)
    assert out.meta["between_block_shrink"] == pytest.approx(0.4)
    assert out.models["all"]["measurement_mode"] == "singleton_copula_calibrated"
    assert out.models["all"]["measurement_blocks_source"] == "implicit_singletons"
