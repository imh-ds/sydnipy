"""Exact numerical parity tests against golden fixtures exported from R `sydni`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sydnipy import load_grit
from sydnipy.mi import normalized_mi_scores
from sydnipy.retention import compute_auto_shrinkage, compute_retention_candidate_n
from sydnipy.stats import (
    cor_shrink,
    empirical_quantile_map,
    shrink_cormat,
    stabilize_correlation_matrix,
)

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "r_golden.json"


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_cor_shrink_matches_corpcor(golden: dict):
    grit = load_grit().dropna().reset_index(drop=True)
    sub = grit.loc[:59, golden["sub_items"]].to_numpy(dtype=float)
    py_cor = cor_shrink(sub)
    r_cor = np.asarray(golden["cor_shrink"], dtype=float)
    assert np.allclose(py_cor, r_cor, atol=1e-10)


def test_stabilize_correlation_matrix_matches_r(golden: dict):
    non_pd = np.asarray(golden["non_pd"], dtype=float)
    py_stab = stabilize_correlation_matrix(non_pd, tol=1e-8)
    r_stab = np.asarray(golden["stabilized"], dtype=float)
    assert np.allclose(py_stab, r_stab, atol=1e-10)


def test_normalized_mi_scores_matches_r(golden: dict):
    mi_df = pd.DataFrame(golden["mi_df"])
    py_nmi = normalized_mi_scores("a", mi_df, list(mi_df.columns))
    for k, r_val in golden["nmi_a"].items():
        assert py_nmi[k] == pytest.approx(float(r_val), abs=1e-8)


def test_retention_candidate_n_matches_r(golden: dict):
    for case in golden["retention_cases"]:
        py_n = compute_retention_candidate_n(
            int(case["n_retained"]), float(case["prevalence"]), float(case["conf"])
        )
        assert py_n == int(case["expected"])


def test_empirical_quantile_map_matches_r(golden: dict):
    u = np.asarray(golden["u_grid"], dtype=float)
    q_int = empirical_quantile_map(u, pd.Series(golden["x_int"], dtype=int))
    assert np.array_equal(q_int.to_numpy(), np.asarray(golden["q_int"], dtype=int))

    q_cont = empirical_quantile_map(u, pd.Series(golden["x_cont"], dtype=float))
    assert np.allclose(q_cont.to_numpy(), np.asarray(golden["q_cont"], dtype=float), atol=1e-10)


def test_auto_shrinkage_and_shrink_cormat_match_r(golden: dict):
    for case in golden["auto_shrink_cases"]:
        assert compute_auto_shrinkage(int(case["n_obs"]), int(case["n_retained"])) == pytest.approx(
            float(case["expected"]), abs=1e-12
        )

    g_cor = np.array([[1.0, 0.8], [0.8, 1.0]])
    glob_cor = np.array([[1.0, 0.2], [0.2, 1.0]])
    py_shrunk = shrink_cormat(g_cor, glob_cor, n_group=15, shrink_const=30)
    assert np.allclose(py_shrunk, np.asarray(golden["shrunk_cor"], dtype=float), atol=1e-12)
