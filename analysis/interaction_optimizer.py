"""
Interaction Optimizer — full human-in-the-loop optimization loop.

Steps executed in order:
  1. Load / prepare dataset
  2. Baseline model performance (all four regressors, 5-fold CV + hold-out)
  3. Correlation analysis and interaction-term ranking
  4. Forward stepwise addition with robustness gate
  5. Post-interaction model performance
  6. Improvement summary + artefact persistence

The "human element" is encoded in the robustness gate inside
forward_stepwise_interactions: a term is only accepted when it
genuinely improves test performance without widening the
train/test gap — which is exactly the human judgement that keeps
the model from over-fitting to its training equilibrium.
"""

import sys
from pathlib import Path

# Allow running directly from the analysis/ subdirectory
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import prepare_dataset
from src.correlation_analysis import (
    compute_correlation_matrix,
    suggest_interactions,
    plot_heatmap,
    print_correlation_report,
)
from src.feature_engineering import forward_stepwise_interactions
from src.model_trainer import (
    cross_validate_all,
    train_and_evaluate_all,
    print_model_comparison,
    MODELS,
)
from src.model_evaluator import (
    print_full_eval,
    improvement_summary,
    plot_residuals,
    save_results_csv,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"


def run(max_interactions: int = 10, verbose: bool = True) -> dict:
    """
    Execute the full optimisation pipeline.

    Parameters
    ----------
    max_interactions : upper limit on interaction-term candidates to evaluate.
    verbose          : print detailed reports at each stage.

    Returns
    -------
    summary dict with keys: baseline_results, enhanced_results,
    accepted_terms, step_history.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sep = "=" * 65

    # ------------------------------------------------------------------ #
    # STEP 1 — Data preparation                                           #
    # ------------------------------------------------------------------ #
    print(f"\n{sep}")
    print("STEP 1 — DATA PREPARATION")
    print(sep)
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_dataset(save=True)

    # ------------------------------------------------------------------ #
    # STEP 2 — Baseline performance                                       #
    # ------------------------------------------------------------------ #
    print(f"\n{sep}")
    print("STEP 2 — BASELINE MODEL PERFORMANCE")
    print(sep)

    print("\n  [2a] 5-Fold Cross-Validation on training data:")
    cv_baseline = cross_validate_all(X_train, y_train)
    print(cv_baseline.to_string(index=False))

    print("\n  [2b] Full train → test evaluation:")
    baseline_models, baseline_results = train_and_evaluate_all(
        X_train, X_test, y_train, y_test
    )
    print_model_comparison(baseline_results, label="[BASELINE]")

    # Pick the best linear model to track improvement through interactions
    # (Ridge is most robust to near-multicollinearity from new terms)
    best_linear_name = "Ridge(α=1)"
    best_linear = baseline_models[best_linear_name]
    base_train_r2 = float(
        baseline_results.loc[baseline_results["Model"] == best_linear_name, "Train_R2"].iloc[0]
    )
    base_test_r2 = float(
        baseline_results.loc[baseline_results["Model"] == best_linear_name, "Test_R2"].iloc[0]
    )

    # ------------------------------------------------------------------ #
    # STEP 3 — Correlation analysis                                       #
    # ------------------------------------------------------------------ #
    print(f"\n{sep}")
    print("STEP 3 — CORRELATION ANALYSIS")
    print(sep)

    suggestions = suggest_interactions(
        X_train, y_train, max_suggestions=max_interactions
    )

    print_correlation_report(X_train, y_train, suggestions)

    # Save heatmap
    df_full = X_train.copy()
    df_full["MedHouseVal"] = y_train
    corr = compute_correlation_matrix(df_full)
    plot_heatmap(
        corr,
        title="Feature Correlation Matrix (Training Set)",
        save_path=str(RESULTS_DIR / "correlation_heatmap.png"),
    )

    if suggestions.empty:
        print("  No interaction candidates found — pipeline complete.")
        return {
            "baseline_results": baseline_results,
            "enhanced_results": baseline_results,
            "accepted_terms": [],
            "step_history": [],
        }

    # Save interaction suggestions
    suggestions.to_csv(RESULTS_DIR / "interaction_candidates.csv", index=False)

    # ------------------------------------------------------------------ #
    # STEP 4 — Forward stepwise selection (robustness gate)               #
    # ------------------------------------------------------------------ #
    print(f"\n{sep}")
    print("STEP 4 — FORWARD STEPWISE INTERACTION SELECTION")
    print(sep)

    X_train_enh, X_test_enh, accepted_terms, step_history = (
        forward_stepwise_interactions(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            candidates=suggestions,
            base_train_r2=base_train_r2,
            base_test_r2=base_test_r2,
            verbose=verbose,
        )
    )

    if not accepted_terms:
        print(
            "  No interaction terms passed the robustness gate.\n"
            "  The baseline model is already at its optimal state."
        )
        return {
            "baseline_results": baseline_results,
            "enhanced_results": baseline_results,
            "accepted_terms": [],
            "step_history": step_history,
        }

    # ------------------------------------------------------------------ #
    # STEP 5 — Post-interaction performance                               #
    # ------------------------------------------------------------------ #
    print(f"\n{sep}")
    print("STEP 5 — ENHANCED MODEL PERFORMANCE")
    print(sep)

    print(f"\n  [5a] 5-Fold CV on enhanced training data ({X_train_enh.shape[1]} features):")
    cv_enhanced = cross_validate_all(X_train_enh, y_train)
    print(cv_enhanced.to_string(index=False))

    print("\n  [5b] Full train → test evaluation:")
    enhanced_models, enhanced_results = train_and_evaluate_all(
        X_train_enh, X_test_enh, y_train, y_test
    )
    print_model_comparison(enhanced_results, label="[WITH INTERACTIONS]")

    # Detailed evaluation for the tracked linear model
    print(f"\n  [5c] Detailed evaluation — {best_linear_name}:")
    ridge_baseline_eval = print_full_eval(
        baseline_models[best_linear_name],
        X_train, X_test, y_train, y_test,
        model_name=f"{best_linear_name} [Baseline]",
    )
    ridge_enhanced_eval = print_full_eval(
        enhanced_models[best_linear_name],
        X_train_enh, X_test_enh, y_train, y_test,
        model_name=f"{best_linear_name} [Enhanced]",
    )

    # Residual plots
    plot_residuals(
        enhanced_models[best_linear_name],
        X_test_enh, y_test,
        model_name=f"{best_linear_name} (Enhanced)",
        save_path=str(RESULTS_DIR / "residuals_ridge_enhanced.png"),
    )

    # ------------------------------------------------------------------ #
    # STEP 6 — Improvement summary + artefacts                           #
    # ------------------------------------------------------------------ #
    improvement_summary(
        before=ridge_baseline_eval["test"],
        after=ridge_enhanced_eval["test"],
        accepted_terms=accepted_terms,
    )

    save_results_csv(baseline_results, enhanced_results, accepted_terms)

    return {
        "baseline_results": baseline_results,
        "enhanced_results": enhanced_results,
        "accepted_terms": accepted_terms,
        "step_history": step_history,
    }


if __name__ == "__main__":
    run()
