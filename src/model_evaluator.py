"""
Model evaluator: detailed metrics, overfitting diagnostics, residual
analysis, and a before/after improvement summary for the interaction
term optimisation cycle.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, label: str = ""
) -> dict:
    """Compute RMSE, MAE, R², and MAPE (when safe)."""
    mse = mean_squared_error(y_true, y_pred)
    metrics = {
        "label": label,
        "R2": round(r2_score(y_true, y_pred), 4),
        "RMSE": round(np.sqrt(mse), 4),
        "MAE": round(mean_absolute_error(y_true, y_pred), 4),
    }
    if not np.any(y_true == 0):
        with np.errstate(divide="ignore", invalid="ignore"):
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        metrics["MAPE_%"] = round(mape, 2)
    return metrics


def overfitting_report(
    train_r2: float,
    test_r2: float,
    threshold: float = 0.05,
) -> dict:
    """
    Categorise model fit status.

    |train_r2 - test_r2| < threshold  -> Good Fit
    train_r2 >> test_r2               -> Overfitting
    train_r2 ~~ test_r2 but both low  -> Underfitting
    """
    gap = train_r2 - test_r2
    if abs(gap) <= threshold:
        status = "Good Fit"
    elif gap > threshold:
        status = "Overfitting"
    else:
        status = "Underfitting / High Variance"

    return {
        "train_r2": round(train_r2, 4),
        "test_r2": round(test_r2, 4),
        "gap": round(gap, 4),
        "threshold": threshold,
        "status": status,
    }


def print_full_eval(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
) -> dict:
    """Print train + test metrics and overfitting diagnosis."""
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_m = regression_metrics(y_train, train_pred, "Train")
    test_m = regression_metrics(y_test, test_pred, "Test")
    fit_status = overfitting_report(train_m["R2"], test_m["R2"])

    sep = "-" * 55
    print(f"\n{sep}")
    print(f"  {model_name}")
    print(sep)
    print(f"  {'Metric':<10}  {'Train':>8}  {'Test':>8}")
    print(f"  {'-'*10}  {'-'*8}  {'-'*8}")
    for key in ("R2", "RMSE", "MAE"):
        t = train_m.get(key, "N/A")
        e = test_m.get(key, "N/A")
        print(f"  {key:<10}  {t:>8}  {e:>8}")
    if "MAPE_%" in train_m:
        print(f"  {'MAPE_%':<10}  {train_m['MAPE_%']:>8}  {test_m.get('MAPE_%', 'N/A'):>8}")
    print(f"\n  Fit status : {fit_status['status']}")
    print(f"  Gap        : {fit_status['gap']:+.4f}  (threshold {fit_status['threshold']})")
    print(sep)

    return {"train": train_m, "test": test_m, "fit_status": fit_status}


def improvement_summary(
    before: dict,
    after: dict,
    accepted_terms: list,
) -> None:
    """
    Print a side-by-side before/after table for the best linear model
    showing how interaction terms changed performance.
    """
    sep = "=" * 65
    print(f"\n{sep}")
    print("INTERACTION TERM OPTIMISATION — IMPROVEMENT SUMMARY")
    print(sep)
    print(f"  Terms added: {len(accepted_terms)}")
    for f1, f2 in accepted_terms:
        print(f"    + {f1} x {f2}")

    print(f"\n  {'Metric':<10}  {'Before':>10}  {'After':>10}  {'Delta':>10}")
    print(f"  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")

    for key in ("R2", "RMSE", "MAE"):
        b = before.get(key, float("nan"))
        a = after.get(key, float("nan"))
        delta = a - b
        sign = "+" if delta >= 0 else ""
        print(f"  {key:<10}  {b:>10.4f}  {a:>10.4f}  {sign}{delta:>9.4f}")

    print(sep + "\n")


def plot_residuals(
    model,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_name: str = "Model",
    save_path: str = None,
) -> None:
    """Residual vs fitted plot + histogram of residuals."""
    preds = model.predict(X_test)
    residuals = y_test - preds

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Residuals vs Fitted
    ax1.scatter(preds, residuals, alpha=0.35, s=12, color="steelblue")
    ax1.axhline(0, color="red", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("Fitted values")
    ax1.set_ylabel("Residuals")
    ax1.set_title(f"{model_name} — Residuals vs Fitted")
    ax1.grid(True, alpha=0.3)

    # Histogram
    ax2.hist(residuals, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    ax2.axvline(0, color="red", linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Residual value")
    ax2.set_ylabel("Count")
    ax2.set_title(f"{model_name} — Residual Distribution")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Residual plot saved -> {save_path}")
    plt.close(fig)


def save_results_csv(
    before_results: pd.DataFrame,
    after_results: pd.DataFrame,
    accepted_terms: list,
) -> None:
    """Persist before/after model comparison tables to results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    before_results.to_csv(RESULTS_DIR / "results_baseline.csv", index=False)
    after_results.to_csv(RESULTS_DIR / "results_with_interactions.csv", index=False)

    terms_df = pd.DataFrame(
        [{"feature_1": f1, "feature_2": f2, "term": f"{f1}_x_{f2}"}
         for f1, f2 in accepted_terms]
    )
    terms_df.to_csv(RESULTS_DIR / "accepted_interaction_terms.csv", index=False)
    print(f"  Results saved to {RESULTS_DIR}/")
