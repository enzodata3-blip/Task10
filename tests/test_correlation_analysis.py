"""
Tests for src/correlation_analysis.py
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.correlation_analysis import (
    compute_correlation_matrix,
    target_correlations,
    high_intercorrelations,
    compute_vif,
    suggest_interactions,
)


@pytest.fixture
def simple_df():
    rng = np.random.default_rng(0)
    n = 200
    a = rng.standard_normal(n)
    b = 0.8 * a + 0.2 * rng.standard_normal(n)   # highly correlated with a
    c = rng.standard_normal(n)                    # independent
    target = 2 * a + 1.5 * c + rng.standard_normal(n) * 0.5
    return pd.DataFrame({"a": a, "b": b, "c": c, "target": target})


# ------------------------------------------------------------------ #
# compute_correlation_matrix                                          #
# ------------------------------------------------------------------ #

def test_correlation_matrix_shape(simple_df):
    corr = compute_correlation_matrix(simple_df)
    assert corr.shape == (4, 4)


def test_correlation_matrix_diagonal(simple_df):
    corr = compute_correlation_matrix(simple_df)
    np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-10)


def test_correlation_matrix_symmetric(simple_df):
    corr = compute_correlation_matrix(simple_df)
    np.testing.assert_allclose(corr.values, corr.values.T, atol=1e-12)


def test_correlation_matrix_spearman(simple_df):
    corr = compute_correlation_matrix(simple_df, method="spearman")
    assert corr.shape == (4, 4)
    np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-10)


# ------------------------------------------------------------------ #
# target_correlations                                                 #
# ------------------------------------------------------------------ #

def test_target_correlations_excludes_self(simple_df):
    tc = target_correlations(simple_df, "target")
    assert "target" not in tc.index


def test_target_correlations_sorted_descending(simple_df):
    tc = target_correlations(simple_df, "target", abs_threshold=0.0)
    abs_vals = tc.abs().values
    assert all(abs_vals[i] >= abs_vals[i + 1] for i in range(len(abs_vals) - 1))


def test_target_correlations_threshold(simple_df):
    tc = target_correlations(simple_df, "target", abs_threshold=0.5)
    assert all(tc.abs() >= 0.5)


def test_target_correlations_invalid_column(simple_df):
    with pytest.raises((KeyError, ValueError)):
        target_correlations(simple_df, "nonexistent")


# ------------------------------------------------------------------ #
# high_intercorrelations                                              #
# ------------------------------------------------------------------ #

def test_high_intercorr_detects_ab(simple_df):
    corr = compute_correlation_matrix(simple_df)
    pairs = high_intercorrelations(corr, threshold=0.7)
    pair_names = {(p[0], p[1]) for p in pairs} | {(p[1], p[0]) for p in pairs}
    assert ("a", "b") in pair_names or ("b", "a") in pair_names


def test_high_intercorr_no_self_pairs(simple_df):
    corr = compute_correlation_matrix(simple_df)
    pairs = high_intercorrelations(corr, threshold=0.0)
    for f1, f2, _ in pairs:
        assert f1 != f2


def test_high_intercorr_sorted(simple_df):
    corr = compute_correlation_matrix(simple_df)
    pairs = high_intercorrelations(corr, threshold=0.0)
    abs_corrs = [abs(p[2]) for p in pairs]
    assert all(abs_corrs[i] >= abs_corrs[i + 1] for i in range(len(abs_corrs) - 1))


# ------------------------------------------------------------------ #
# compute_vif                                                         #
# ------------------------------------------------------------------ #

def test_vif_columns(simple_df):
    X = simple_df.drop(columns=["target"])
    vif_df = compute_vif(X)
    assert set(vif_df["Feature"]) == {"a", "b", "c"}


def test_vif_a_b_high(simple_df):
    """a and b are highly correlated, so their VIFs should be elevated."""
    X = simple_df.drop(columns=["target"])
    vif_df = compute_vif(X).set_index("Feature")
    assert vif_df.loc["a", "VIF"] > 2.0
    assert vif_df.loc["b", "VIF"] > 2.0


def test_vif_c_low(simple_df):
    """c is independent, VIF should be near 1."""
    X = simple_df.drop(columns=["target"])
    vif_df = compute_vif(X).set_index("Feature")
    assert vif_df.loc["c", "VIF"] < 3.0


# ------------------------------------------------------------------ #
# suggest_interactions                                                #
# ------------------------------------------------------------------ #

def test_suggest_interactions_returns_dataframe(simple_df):
    X = simple_df.drop(columns=["target"])
    y = simple_df["target"].values
    result = suggest_interactions(X, y, target_corr_threshold=0.1)
    assert isinstance(result, pd.DataFrame)


def test_suggest_interactions_expected_columns(simple_df):
    X = simple_df.drop(columns=["target"])
    y = simple_df["target"].values
    result = suggest_interactions(X, y)
    expected = {"feature_1", "feature_2", "r_feat1_target", "r_feat2_target",
                "r_between", "score", "vif_concern"}
    assert expected.issubset(set(result.columns))


def test_suggest_interactions_no_self_pairs(simple_df):
    X = simple_df.drop(columns=["target"])
    y = simple_df["target"].values
    result = suggest_interactions(X, y)
    if not result.empty:
        assert (result["feature_1"] != result["feature_2"]).all()


def test_suggest_interactions_sorted_by_score(simple_df):
    X = simple_df.drop(columns=["target"])
    y = simple_df["target"].values
    result = suggest_interactions(X, y)
    if len(result) > 1:
        assert (result["score"].values[:-1] >= result["score"].values[1:]).all()


def test_suggest_interactions_max_limit(simple_df):
    X = simple_df.drop(columns=["target"])
    y = simple_df["target"].values
    result = suggest_interactions(X, y, max_suggestions=1)
    assert len(result) <= 1
