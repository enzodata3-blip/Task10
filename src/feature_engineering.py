"""
Feature engineering: create and validate interaction terms.

The key discipline here is forward-stepwise addition with a robustness
gate: an interaction term is only kept if it improves TEST performance
without widening the train/test R² gap beyond MAX_GAP_INCREASE.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

MAX_GAP_INCREASE = 0.03   # keep a term only if gap doesn't grow more than this


def make_interaction(
    df: pd.DataFrame, feature_1: str, feature_2: str
) -> pd.Series:
    """Return the element-wise product of two feature columns."""
    name = f"{feature_1}_x_{feature_2}"
    return df[feature_1] * df[feature_2], name


def add_interactions(
    df: pd.DataFrame,
    pairs: list,
) -> pd.DataFrame:
    """
    Add all interaction terms from a list of (feat1, feat2) tuples.
    Returns new DataFrame without modifying the original.
    """
    out = df.copy()
    for f1, f2 in pairs:
        if f1 not in df.columns or f2 not in df.columns:
            print(f"Warning: Skipping {f1} x {f2} — one or both columns not found")
            continue
        series, name = make_interaction(df, f1, f2)
        out[name] = series
    return out


def forward_stepwise_interactions(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    candidates: pd.DataFrame,
    base_train_r2: float,
    base_test_r2: float,
    alpha: float = 1.0,
    max_gap_increase: float = MAX_GAP_INCREASE,
    verbose: bool = True,
) -> tuple:
    """
    Greedily add interaction terms one at a time.

    Each candidate is evaluated by temporarily adding it and re-fitting a
    Ridge model.  The term is accepted only when:
        1. test R² improves (strictly better than current best test R²), AND
        2. the train/test R² gap does not widen by more than max_gap_increase.

    Parameters
    ----------
    candidates : DataFrame from suggest_interactions(), sorted by score desc.
    base_train_r2 / base_test_r2 : starting performance (no interactions).
    alpha : Ridge regularisation strength.

    Returns
    -------
    X_train_final, X_test_final  : feature matrices with accepted terms added.
    accepted                     : list of (feat1, feat2) tuples kept.
    history                      : list of dicts tracking each evaluation step.
    """
    X_tr = X_train.copy()
    X_te = X_test.copy()
    accepted = []
    history = []

    current_train_r2 = base_train_r2
    current_test_r2 = base_test_r2

    if verbose:
        sep = "-" * 65
        print(f"\n{sep}")
        print("FORWARD STEPWISE INTERACTION TERM SELECTION")
        print(f"  Base  train R² = {base_train_r2:.4f}")
        print(f"  Base  test  R² = {base_test_r2:.4f}")
        print(f"  Gap tolerance  = {max_gap_increase:.3f}")
        print(sep)

    for _, row in candidates.iterrows():
        f1, f2 = row["feature_1"], row["feature_2"]

        # Skip if either original feature was already dropped
        if f1 not in X_tr.columns or f2 not in X_tr.columns:
            if verbose:
                print(f"  SKIP  {f1} x {f2}  (source column missing)")
            continue

        name = f"{f1}_x_{f2}"
        if name in X_tr.columns:
            if verbose:
                print(f"  SKIP  {name}  (already added)")
            continue

        # Temporarily add the interaction term
        tr_trial = X_tr.copy()
        te_trial = X_te.copy()
        s_tr, _ = make_interaction(X_train, f1, f2)
        s_te, _ = make_interaction(X_test, f1, f2)

        # Align to current accumulated feature set
        tr_trial[name] = s_tr.reindex(tr_trial.index)
        te_trial[name] = s_te.reindex(te_trial.index)

        model = Ridge(alpha=alpha)
        model.fit(tr_trial, y_train)

        trial_train_r2 = r2_score(y_train, model.predict(tr_trial))
        trial_test_r2 = r2_score(y_test, model.predict(te_trial))
        trial_gap = trial_train_r2 - trial_test_r2
        current_gap = current_train_r2 - current_test_r2
        gap_increase = trial_gap - current_gap

        improves_test = trial_test_r2 > current_test_r2
        gap_ok = gap_increase <= max_gap_increase

        decision = "ACCEPT" if (improves_test and gap_ok) else "REJECT"

        record = {
            "term": name,
            "trial_train_r2": round(trial_train_r2, 4),
            "trial_test_r2": round(trial_test_r2, 4),
            "delta_test_r2": round(trial_test_r2 - current_test_r2, 4),
            "gap_increase": round(gap_increase, 4),
            "decision": decision,
        }
        history.append(record)

        if verbose:
            sign = "+" if record["delta_test_r2"] >= 0 else ""
            print(
                f"  {decision:<7}  {name:<30}"
                f"  test R²: {trial_test_r2:.4f} "
                f"({sign}{record['delta_test_r2']:.4f})"
                f"  gap Δ: {gap_increase:+.4f}"
            )

        if decision == "ACCEPT":
            X_tr[name] = tr_trial[name]
            X_te[name] = te_trial[name]
            accepted.append((f1, f2))
            current_train_r2 = trial_train_r2
            current_test_r2 = trial_test_r2

    if verbose:
        print(sep)
        print(f"  Accepted {len(accepted)} interaction term(s): "
              f"{[f'{a} x {b}' for a, b in accepted] or 'none'}")
        print(f"  Final  train R² = {current_train_r2:.4f}")
        print(f"  Final  test  R² = {current_test_r2:.4f}")
        print(sep + "\n")

    return X_tr, X_te, accepted, history
