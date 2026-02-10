"""
Correlation analysis utilities for identifying interaction terms.

This module provides functions to analyze correlations and identify
potential interaction terms to improve model performance.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns


def compute_correlation_matrix(
    df: pd.DataFrame,
    method: str = 'pearson'
) -> pd.DataFrame:
    """
    Compute correlation matrix for all numeric columns.

    Args:
        df: Input DataFrame
        method: Correlation method ('pearson', 'spearman', 'kendall')

    Returns:
        Correlation matrix as DataFrame
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr(method=method)
    return corr_matrix


def identify_high_correlations(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.7,
    exclude_diagonal: bool = True
) -> List[Tuple[str, str, float]]:
    """
    Identify pairs of variables with high correlation.

    Args:
        corr_matrix: Correlation matrix
        threshold: Minimum correlation threshold (absolute value)
        exclude_diagonal: Whether to exclude self-correlations

    Returns:
        List of (var1, var2, correlation) tuples sorted by absolute correlation
    """
    high_corr = []

    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1 if exclude_diagonal else i, len(corr_matrix.columns)):
            var1 = corr_matrix.columns[i]
            var2 = corr_matrix.columns[j]
            corr_value = corr_matrix.iloc[i, j]

            if abs(corr_value) >= threshold:
                high_corr.append((var1, var2, corr_value))

    # Sort by absolute correlation value (descending)
    high_corr.sort(key=lambda x: abs(x[2]), reverse=True)

    return high_corr


def identify_target_correlations(
    df: pd.DataFrame,
    target_column: str,
    threshold: float = 0.3,
    method: str = 'pearson'
) -> pd.Series:
    """
    Identify features with high correlation to target variable.

    Args:
        df: Input DataFrame
        target_column: Name of target variable column
        threshold: Minimum correlation threshold (absolute value)
        method: Correlation method

    Returns:
        Series of correlations with target, filtered by threshold
    """
    numeric_df = df.select_dtypes(include=[np.number])

    if target_column not in numeric_df.columns:
        raise ValueError(f"Target column '{target_column}' not found in numeric columns")

    target_corr = numeric_df.corr(method=method)[target_column]

    # Remove self-correlation and filter by threshold
    target_corr = target_corr[target_corr.index != target_column]
    target_corr = target_corr[abs(target_corr) >= threshold]

    return target_corr.sort_values(ascending=False)


def suggest_interaction_terms(
    df: pd.DataFrame,
    target_column: str,
    max_interactions: int = 10,
    target_corr_threshold: float = 0.3,
    feature_corr_threshold: float = 0.5
) -> List[Tuple[str, str, Dict[str, float]]]:
    """
    Suggest potential interaction terms based on correlation analysis.

    Strategy: Look for pairs of features that both correlate with the target
    and have moderate correlation with each other (not too high to avoid
    multicollinearity, not too low to be meaningful).

    Args:
        df: Input DataFrame
        target_column: Name of target variable
        max_interactions: Maximum number of interactions to suggest
        target_corr_threshold: Minimum correlation with target
        feature_corr_threshold: Maximum correlation between features

    Returns:
        List of suggested (feature1, feature2, metrics) tuples
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()

    # Get features correlated with target
    target_corr = identify_target_correlations(
        df, target_column, threshold=target_corr_threshold
    )

    candidate_features = list(target_corr.index)
    suggestions = []

    # Find pairs of candidate features with moderate correlation
    for i, feat1 in enumerate(candidate_features):
        for feat2 in candidate_features[i+1:]:
            feature_corr = abs(corr_matrix.loc[feat1, feat2])

            # We want moderate correlation between features
            # Too high = multicollinearity, too low = no interaction effect
            if 0.2 <= feature_corr <= feature_corr_threshold:
                metrics = {
                    'feat1_target_corr': target_corr[feat1],
                    'feat2_target_corr': target_corr[feat2],
                    'features_corr': corr_matrix.loc[feat1, feat2],
                    'combined_score': abs(target_corr[feat1]) + abs(target_corr[feat2])
                }
                suggestions.append((feat1, feat2, metrics))

    # Sort by combined correlation score
    suggestions.sort(key=lambda x: x[2]['combined_score'], reverse=True)

    return suggestions[:max_interactions]


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Correlation Matrix",
    figsize: Tuple[int, int] = (12, 10),
    save_path: Optional[str] = None
) -> None:
    """
    Plot correlation matrix as a heatmap.

    Args:
        corr_matrix: Correlation matrix to plot
        title: Plot title
        figsize: Figure size (width, height)
        save_path: Optional path to save figure
    """
    plt.figure(figsize=figsize)

    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    # Plot heatmap
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )

    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correlation heatmap saved to {save_path}")

    plt.show()


def create_interaction_features(
    df: pd.DataFrame,
    interaction_pairs: List[Tuple[str, str]]
) -> pd.DataFrame:
    """
    Create interaction features by multiplying pairs of columns.

    Args:
        df: Input DataFrame
        interaction_pairs: List of (feature1, feature2) tuples

    Returns:
        DataFrame with original columns plus interaction features
    """
    df_with_interactions = df.copy()

    for feat1, feat2 in interaction_pairs:
        if feat1 not in df.columns or feat2 not in df.columns:
            print(f"Warning: Skipping {feat1} × {feat2} - columns not found")
            continue

        interaction_name = f"{feat1}_x_{feat2}"
        df_with_interactions[interaction_name] = df[feat1] * df[feat2]
        print(f"Created interaction term: {interaction_name}")

    return df_with_interactions
