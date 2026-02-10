"""
Model trainer: fit and compare four regression models.

Models compared:
  1. LinearRegression   — unregularised OLS, interpretable baseline
  2. Ridge              — L2 regularisation, handles mild multicollinearity
  3. Lasso              — L1 regularisation, implicit feature selection
  4. RandomForest       — non-parametric, captures non-linearities;
                          used as an upper-bound reference

All models are wrapped with cross-validation so the reported scores are
stable estimates, not lucky single-split values.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score
import warnings

CV_FOLDS = 5
RANDOM_STATE = 42

MODELS = {
    "LinearRegression": LinearRegression(),
    "Ridge(α=1)": Ridge(alpha=1.0),
    "Lasso(α=0.01)": Lasso(alpha=0.01, max_iter=5000),
    "RandomForest": RandomForestRegressor(
        n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
    ),
}


def train_single(model, X_train: pd.DataFrame, y_train: np.ndarray):
    """Fit and return the model."""
    model.fit(X_train, y_train)
    return model


def cross_validate_all(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: int = CV_FOLDS,
) -> pd.DataFrame:
    """
    K-fold cross-validation on training data for each model.
    Returns a DataFrame with mean and std R² per model.
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in MODELS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(
                model, X_train, y_train, cv=kf, scoring="r2", n_jobs=-1
            )
        rows.append(
            {
                "Model": name,
                f"CV_R2_mean ({cv}-fold)": round(scores.mean(), 4),
                "CV_R2_std": round(scores.std(), 4),
            }
        )
    return pd.DataFrame(rows).sort_values(
        f"CV_R2_mean ({cv}-fold)", ascending=False
    ).reset_index(drop=True)


def train_and_evaluate_all(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple:
    """
    Train every model on the full training set, evaluate on test set.

    Returns
    -------
    fitted_models : dict {name: fitted_model}
    results_df    : DataFrame with train R², test R², gap, and RMSE columns
    """
    fitted_models = {}
    rows = []

    for name, proto in MODELS.items():
        model = clone(proto)  # fresh instance — never mutates module-level MODELS
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        train_rmse = np.sqrt(np.mean((y_train - train_pred) ** 2))
        test_rmse = np.sqrt(np.mean((y_test - test_pred) ** 2))

        fitted_models[name] = model
        rows.append(
            {
                "Model": name,
                "Train_R2": round(train_r2, 4),
                "Test_R2": round(test_r2, 4),
                "Gap": round(train_r2 - test_r2, 4),
                "Train_RMSE": round(train_rmse, 4),
                "Test_RMSE": round(test_rmse, 4),
            }
        )

    results_df = pd.DataFrame(rows).sort_values("Test_R2", ascending=False).reset_index(drop=True)
    return fitted_models, results_df


def print_model_comparison(results_df: pd.DataFrame, label: str = "") -> None:
    """Pretty-print the results table."""
    sep = "=" * 70
    title = f"MODEL COMPARISON  {label}".strip()
    print(f"\n{sep}")
    print(title)
    print(sep)
    print(results_df.to_string(index=False))
    print(sep + "\n")
