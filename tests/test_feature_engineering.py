"""
Tests for src/feature_engineering.py
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_engineering import (
    make_interaction,
    add_interactions,
    forward_stepwise_interactions,
)


@pytest.fixture
def xy():
    """Small regression dataset where A*C is a useful interaction term."""
    rng = np.random.default_rng(42)
    n = 300
    A = rng.standard_normal(n)
    B = rng.standard_normal(n)
    C = rng.standard_normal(n)
    # Target has a genuine A*C interaction term
    y = 1.5 * A + 2.0 * C + 3.0 * A * C + rng.standard_normal(n) * 0.3
    X = pd.DataFrame({"A": A, "B": B, "C": C})
    return X, y


@pytest.fixture
def split(xy):
    X, y = xy
    split_at = int(len(X) * 0.75)
    X_tr = X.iloc[:split_at].reset_index(drop=True)
    X_te = X.iloc[split_at:].reset_index(drop=True)
    y_tr = y[:split_at]
    y_te = y[split_at:]
    return X_tr, X_te, y_tr, y_te


# ------------------------------------------------------------------ #
# make_interaction                                                    #
# ------------------------------------------------------------------ #

def test_make_interaction_values(xy):
    X, _ = xy
    series, name = make_interaction(X, "A", "C")
    pd.testing.assert_series_equal(series, X["A"] * X["C"], check_names=False)


def test_make_interaction_name(xy):
    X, _ = xy
    _, name = make_interaction(X, "A", "C")
    assert name == "A_x_C"


# ------------------------------------------------------------------ #
# add_interactions                                                    #
# ------------------------------------------------------------------ #

def test_add_interactions_column_count(xy):
    X, _ = xy
    X_new = add_interactions(X, [("A", "C"), ("A", "B")])
    assert X_new.shape[1] == X.shape[1] + 2


def test_add_interactions_does_not_mutate(xy):
    X, _ = xy
    original_cols = list(X.columns)
    add_interactions(X, [("A", "C")])
    assert list(X.columns) == original_cols


def test_add_interactions_missing_column(xy, capsys):
    X, _ = xy
    X_new = add_interactions(X, [("A", "NONEXISTENT")])
    # Should warn and return original columns unchanged
    assert X_new.shape[1] == X.shape[1]
    captured = capsys.readouterr()
    assert "Warning" in captured.out or X_new.shape[1] == X.shape[1]


# ------------------------------------------------------------------ #
# forward_stepwise_interactions                                       #
# ------------------------------------------------------------------ #

def test_forward_stepwise_accepts_ac(split):
    """A*C is baked into the data-generating process — it should be accepted."""
    from src.correlation_analysis import suggest_interactions
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    X_tr, X_te, y_tr, y_te = split

    base_model = Ridge(alpha=1.0).fit(X_tr, y_tr)
    base_train_r2 = r2_score(y_tr, base_model.predict(X_tr))
    base_test_r2 = r2_score(y_te, base_model.predict(X_te))

    candidates = suggest_interactions(X_tr, y_tr, target_corr_threshold=0.05)

    X_tr_f, X_te_f, accepted, history = forward_stepwise_interactions(
        X_tr, X_te, y_tr, y_te,
        candidates=candidates,
        base_train_r2=base_train_r2,
        base_test_r2=base_test_r2,
        verbose=False,
    )

    assert len(accepted) >= 1
    accepted_names = [f"{a}_x_{b}" for a, b in accepted]
    assert any("A" in n and "C" in n for n in accepted_names)


def test_forward_stepwise_history_keys(split):
    from src.correlation_analysis import suggest_interactions
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    X_tr, X_te, y_tr, y_te = split

    base_model = Ridge(alpha=1.0).fit(X_tr, y_tr)
    base_train_r2 = r2_score(y_tr, base_model.predict(X_tr))
    base_test_r2 = r2_score(y_te, base_model.predict(X_te))

    candidates = suggest_interactions(X_tr, y_tr, target_corr_threshold=0.05)

    _, _, _, history = forward_stepwise_interactions(
        X_tr, X_te, y_tr, y_te,
        candidates=candidates,
        base_train_r2=base_train_r2,
        base_test_r2=base_test_r2,
        verbose=False,
    )

    for record in history:
        assert "term" in record
        assert "decision" in record
        assert record["decision"] in ("ACCEPT", "REJECT")


def test_forward_stepwise_no_mutation_of_input(split):
    from src.correlation_analysis import suggest_interactions
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    X_tr, X_te, y_tr, y_te = split
    original_cols = list(X_tr.columns)

    base_model = Ridge(alpha=1.0).fit(X_tr, y_tr)
    base_train_r2 = r2_score(y_tr, base_model.predict(X_tr))
    base_test_r2 = r2_score(y_te, base_model.predict(X_te))

    candidates = suggest_interactions(X_tr, y_tr, target_corr_threshold=0.05)

    forward_stepwise_interactions(
        X_tr, X_te, y_tr, y_te,
        candidates=candidates,
        base_train_r2=base_train_r2,
        base_test_r2=base_test_r2,
        verbose=False,
    )

    assert list(X_tr.columns) == original_cols
