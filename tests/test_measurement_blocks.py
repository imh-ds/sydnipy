"""Tests for measurement-block parsing, shrinkage matrices, and restoration."""

from __future__ import annotations

import numpy as np
import pytest

from sydnipy.measurement import (
    apply_block_shrinkage,
    as_measurement_blocks,
    make_block_shrinkage_matrix,
    make_measurement_score_plan,
    restore_within_block_correlations,
)


def test_plain_measurement_blocks_add_singletons():
    blocks = as_measurement_blocks(
        {"alpha": ["a1", "a2"], "beta": ["b1", "b2"]},
        ["a1", "a2", "b1", "b2", "x"],
    )
    assert list(blocks.keys()) == ["alpha", "beta", "x"]
    assert blocks["x"] == ["x"]


def test_cscore_higher_order_composites_merged():
    composite_list = {
        "lower": {
            "consistency_interest": ["gs2", "gs3"],
            "perseverance_effort": ["gs1", "gs4"],
            "extraversion": ["e1", "e2"],
        },
        "higher": {"grit": ["consistency_interest", "perseverance_effort"]},
    }
    blocks = as_measurement_blocks(composite_list, ["gs1", "gs2", "gs3", "gs4", "e1", "e2", "x"])
    assert sorted(blocks["grit"]) == ["gs1", "gs2", "gs3", "gs4"]
    assert blocks["extraversion"] == ["e1", "e2"]
    assert blocks["x"] == ["x"]
    assert "consistency_interest" not in blocks
    assert "perseverance_effort" not in blocks


def test_measurement_block_validation_rejects_missing_and_duplicates():
    with pytest.raises(ValueError, match="not present in `variables`"):
        as_measurement_blocks({"alpha": ["a1", "missing"]}, ["a1", "a2"])

    with pytest.raises(ValueError, match="more than one final block"):
        as_measurement_blocks({"alpha": ["a1", "a2"], "beta": ["a2", "b1"]}, ["a1", "a2", "b1"])

    with pytest.raises(ValueError, match="references lower-order composites"):
        as_measurement_blocks(
            {"lower": {"alpha": ["a1", "a2"]}, "higher": {"total": ["alpha", "missing_lower"]}},
            ["a1", "a2"],
        )


def test_hierarchical_plan_preserves_order_and_rejects_overlap():
    composite_list = {
        "lower": {
            "ses": ["mom", "dad"],
            "material": ["m1", "m2"],
            "luck": ["l1", "l2"],
            "fate": ["f1", "f2"],
        },
        "higher": {"chance": ["luck", "fate"]},
    }
    plan = make_measurement_score_plan(composite_list, ["m1", "m2", "l1", "l2", "f1", "f2"])
    assert list(plan.leaf_blocks.keys()) == ["material", "luck", "fate"]
    assert plan.family_names == ["material", "chance"]
    assert plan.structural_families["chance"].leaf_blocks == ["luck", "fate"]
    assert plan.ignored_composites == ["ses"]

    overlapping = {
        "lower": composite_list["lower"],
        "higher": {"chance": ["luck", "fate"], "fortune": ["luck", "material"]},
    }
    with pytest.raises(ValueError, match="only one final structural family"):
        make_measurement_score_plan(overlapping, ["m1", "m2", "l1", "l2", "f1", "f2"])


def test_block_shrinkage_matrix_and_attenuation():
    vars_ = ["a1", "a2", "b1", "b2"]
    blocks = {"alpha": ["a1", "a2"], "beta": ["b1", "b2"]}
    mat = make_block_shrinkage_matrix(vars_, blocks, between_block_shrink=0.25)
    assert np.allclose(np.diag(mat.to_numpy()), 1.0)
    assert mat.loc["a1", "a2"] == 1.0
    assert mat.loc["b1", "b2"] == 1.0
    assert mat.loc["a1", "b1"] == 0.25

    cor = np.full((4, 4), 0.8)
    np.fill_diagonal(cor, 1.0)
    shrink = make_block_shrinkage_matrix(vars_, blocks, between_block_shrink=0.5)
    out = apply_block_shrinkage(cor, shrink, vars_)
    assert np.allclose(np.diag(out), 1.0)
    assert abs(out[0, 1]) > abs(out[0, 2])


def test_restore_within_block_correlations():
    vars_ = ["a1", "a2", "b1", "b2"]
    blocks = {"alpha": ["a1", "a2"], "beta": ["b1", "b2"]}
    target = np.full((4, 4), 0.1)
    np.fill_diagonal(target, 1.0)
    target[0, 1] = target[1, 0] = 0.2
    target[2, 3] = target[3, 2] = 0.3

    ref = target.copy()
    ref[0, 1] = ref[1, 0] = 0.75
    ref[2, 3] = ref[3, 2] = 0.65

    out = restore_within_block_correlations(target, ref, vars_, blocks)
    assert out[0, 1] == pytest.approx(0.75)
    assert out[2, 3] == pytest.approx(0.65)
    assert out[0, 2] == pytest.approx(0.1)
    assert np.allclose(np.diag(out), 1.0)
