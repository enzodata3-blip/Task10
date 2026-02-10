"""
Model evaluation utilities for comparing training and test performance.

This module provides comprehensive evaluation metrics and visualization
tools to ensure robust model performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error
)
import matplotlib.pyplot as plt


def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dataset_name: str = "Dataset"
) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics.

    Args:
        y_true: True target values
        y_pred: Predicted target values
        dataset_name: Name of dataset for display purposes

    Returns:
        Dictionary of metric names and values
    """
    metrics = {
        f'{dataset_name}_MSE': mean_squared_error(y_true, y_pred),
        f'{dataset_name}_RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        f'{dataset_name}_MAE': mean_absolute_error(y_true, y_pred),
        f'{dataset_name}_R2': r2_score(y_true, y_pred),
    }

    # Add MAPE if there are no zeros in y_true
    if not np.any(y_true == 0):
        metrics[f'{dataset_name}_MAPE'] = mean_absolute_percentage_error(y_true, y_pred)

    return metrics


def evaluate_train_test_performance(
    model: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_name: str = "Model"
) -> pd.DataFrame:
    """
    Evaluate model performance on both training and test sets.

    Args:
        model: Trained model with predict method
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        model_name: Name of model for reporting

    Returns:
        DataFrame comparing train and test metrics
    """
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics for both sets
    train_metrics = calculate_regression_metrics(y_train, y_train_pred, "Train")
    test_metrics = calculate_regression_metrics(y_test, y_test_pred, "Test")

    # Combine metrics
    all_metrics = {**train_metrics, **test_metrics}

    # Create comparison DataFrame
    metrics_df = pd.DataFrame({
        'Metric': [k.split('_', 1)[1] for k in train_metrics.keys()],
        'Train': list(train_metrics.values()),
        'Test': list(test_metrics.values())
    })

    # Calculate overfitting indicators
    metrics_df['Difference'] = metrics_df['Test'] - metrics_df['Train']
    metrics_df['Ratio'] = metrics_df['Test'] / metrics_df['Train']

    print(f"\n{'='*60}")
    print(f"{model_name} Performance Summary")
    print(f"{'='*60}")
    print(metrics_df.to_string(index=False))
    print(f"{'='*60}\n")

    return metrics_df


def plot_predictions_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dataset_name: str = "Test",
    save_path: Optional[str] = None
) -> None:
    """
    Plot predicted vs actual values.

    Args:
        y_true: True target values
        y_pred: Predicted values
        dataset_name: Name of dataset
        save_path: Optional path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter plot: Predicted vs Actual
    ax1.scatter(y_true, y_pred, alpha=0.5, edgecolors='k', linewidths=0.5)
    ax1.plot([y_true.min(), y_true.max()],
             [y_true.min(), y_true.max()],
             'r--', lw=2, label='Perfect Prediction')
    ax1.set_xlabel('Actual Values', fontsize=12)
    ax1.set_ylabel('Predicted Values', fontsize=12)
    ax1.set_title(f'{dataset_name} Set: Predicted vs Actual', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Residual plot
    residuals = y_true - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.5, edgecolors='k', linewidths=0.5)
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel('Predicted Values', fontsize=12)
    ax2.set_ylabel('Residuals', fontsize=12)
    ax2.set_title(f'{dataset_name} Set: Residual Plot', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Prediction plot saved to {save_path}")

    plt.show()


def compare_models(
    results: List[Dict[str, Any]],
    metric: str = 'Test_R2',
    ascending: bool = False
) -> pd.DataFrame:
    """
    Compare multiple models based on their evaluation metrics.

    Args:
        results: List of dictionaries containing model results
                 Each dict should have 'model_name' and metric keys
        metric: Metric to sort by
        ascending: Sort order

    Returns:
        DataFrame comparing all models
    """
    comparison_df = pd.DataFrame(results)

    if metric in comparison_df.columns:
        comparison_df = comparison_df.sort_values(metric, ascending=ascending)

    return comparison_df


def check_overfitting(
    train_score: float,
    test_score: float,
    threshold: float = 0.1,
    metric_name: str = "R²"
) -> Dict[str, Any]:
    """
    Check for overfitting based on train/test score difference.

    Args:
        train_score: Training set score
        test_score: Test set score
        threshold: Maximum acceptable difference
        metric_name: Name of metric being checked

    Returns:
        Dictionary with overfitting analysis
    """
    difference = abs(train_score - test_score)
    is_overfitting = difference > threshold

    # Determine if it's overfitting or underfitting
    if train_score > test_score:
        status = "OVERFITTING" if is_overfitting else "Good Fit"
        explanation = "Model performs significantly better on training data"
    else:
        status = "Underfitting" if is_overfitting else "Good Fit"
        explanation = "Model performs better on test data (unusual)"

    analysis = {
        'status': status,
        'train_score': train_score,
        'test_score': test_score,
        'difference': difference,
        'threshold': threshold,
        'is_problematic': is_overfitting,
        'explanation': explanation
    }

    print(f"\n{'='*50}")
    print(f"Overfitting Analysis ({metric_name})")
    print(f"{'='*50}")
    print(f"Status: {status}")
    print(f"Train {metric_name}: {train_score:.4f}")
    print(f"Test {metric_name}: {test_score:.4f}")
    print(f"Difference: {difference:.4f} (Threshold: {threshold})")
    print(f"Explanation: {explanation}")
    print(f"{'='*50}\n")

    return analysis


def feature_importance_analysis(
    model: Any,
    feature_names: List[str],
    top_n: int = 15,
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Analyze and plot feature importance.

    Args:
        model: Trained model with feature_importances_ or coef_ attribute
        feature_names: List of feature names
        top_n: Number of top features to display
        save_path: Optional path to save figure

    Returns:
        DataFrame of feature importance scores
    """
    # Get feature importance
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_)
    else:
        raise ValueError("Model does not have feature_importances_ or coef_ attribute")

    # Create DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    })

    # Sort by importance
    importance_df = importance_df.sort_values('Importance', ascending=False)

    # Plot top N features
    plt.figure(figsize=(10, 6))
    top_features = importance_df.head(top_n)
    plt.barh(range(len(top_features)), top_features['Importance'])
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Top {top_n} Feature Importance', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")

    plt.show()

    return importance_df
