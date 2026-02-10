"""
Main correlation analysis script for identifying interaction terms.

This script demonstrates the workflow for:
1. Loading and exploring data
2. Computing correlation matrices
3. Identifying potential interaction terms
4. Creating interaction features
5. Comparing model performance before/after
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.correlation_analysis import (
    compute_correlation_matrix,
    identify_high_correlations,
    identify_target_correlations,
    suggest_interaction_terms,
    plot_correlation_heatmap,
    create_interaction_features
)


def analyze_correlations(
    df: pd.DataFrame,
    target_column: str,
    output_dir: str = "analysis/results"
) -> dict:
    """
    Perform comprehensive correlation analysis on dataset.

    Args:
        df: Input DataFrame
        target_column: Name of target variable
        output_dir: Directory to save analysis results

    Returns:
        Dictionary containing analysis results
    """
    print("\n" + "="*70)
    print("CORRELATION ANALYSIS REPORT")
    print("="*70)

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = {}

    # 1. Compute correlation matrix
    print("\n[1] Computing correlation matrix...")
    corr_matrix = compute_correlation_matrix(df, method='pearson')
    results['correlation_matrix'] = corr_matrix

    # Save correlation matrix
    corr_matrix.to_csv(f"{output_dir}/correlation_matrix.csv")
    print(f"    ✓ Saved to {output_dir}/correlation_matrix.csv")

    # 2. Identify high correlations between features
    print("\n[2] Identifying high correlations between features...")
    high_corr = identify_high_correlations(corr_matrix, threshold=0.7)
    results['high_correlations'] = high_corr

    if high_corr:
        print(f"    Found {len(high_corr)} highly correlated pairs:")
        for var1, var2, corr in high_corr[:5]:  # Show top 5
            print(f"      • {var1} × {var2}: {corr:.3f}")
        if len(high_corr) > 5:
            print(f"      ... and {len(high_corr) - 5} more")
    else:
        print("    No highly correlated pairs found (threshold: 0.7)")

    # 3. Identify target correlations
    print(f"\n[3] Analyzing correlations with target: '{target_column}'...")
    target_corr = identify_target_correlations(
        df, target_column, threshold=0.3
    )
    results['target_correlations'] = target_corr

    print(f"    Found {len(target_corr)} features correlated with target:")
    for feature, corr in target_corr.head(10).items():
        print(f"      • {feature}: {corr:.3f}")

    # Save target correlations
    target_corr.to_csv(f"{output_dir}/target_correlations.csv")
    print(f"    ✓ Saved to {output_dir}/target_correlations.csv")

    # 4. Suggest interaction terms
    print("\n[4] Suggesting potential interaction terms...")
    interactions = suggest_interaction_terms(
        df,
        target_column,
        max_interactions=10,
        target_corr_threshold=0.3,
        feature_corr_threshold=0.5
    )
    results['suggested_interactions'] = interactions

    if interactions:
        print(f"    Suggested {len(interactions)} interaction terms:")
        for i, (feat1, feat2, metrics) in enumerate(interactions, 1):
            print(f"      {i}. {feat1} × {feat2}")
            print(f"         - {feat1} → target: {metrics['feat1_target_corr']:.3f}")
            print(f"         - {feat2} → target: {metrics['feat2_target_corr']:.3f}")
            print(f"         - {feat1} ↔ {feat2}: {metrics['features_corr']:.3f}")

        # Save interaction suggestions
        interactions_df = pd.DataFrame([
            {
                'feature_1': f1,
                'feature_2': f2,
                **metrics
            }
            for f1, f2, metrics in interactions
        ])
        interactions_df.to_csv(f"{output_dir}/suggested_interactions.csv", index=False)
        print(f"    ✓ Saved to {output_dir}/suggested_interactions.csv")
    else:
        print("    No suitable interaction terms found with current thresholds")

    # 5. Plot correlation heatmap
    print("\n[5] Generating correlation heatmap...")
    try:
        plot_correlation_heatmap(
            corr_matrix,
            title="Feature Correlation Matrix",
            save_path=f"{output_dir}/correlation_heatmap.png"
        )
        print(f"    ✓ Saved to {output_dir}/correlation_heatmap.png")
    except Exception as e:
        print(f"    ⚠ Could not generate plot: {e}")

    print("\n" + "="*70)
    print("CORRELATION ANALYSIS COMPLETE")
    print("="*70 + "\n")

    return results


def main():
    """
    Example usage of correlation analysis.
    """
    print("Correlation Analysis Script")
    print("This script requires a dataset to analyze.")
    print("\nUsage:")
    print("  from analysis.correlation_study import analyze_correlations")
    print("  results = analyze_correlations(df, target_column='target')")
    print("\nOr run with your own data:")
    print("  # Load your data")
    print("  df = pd.read_csv('data/processed/your_data.csv')")
    print("  results = analyze_correlations(df, 'your_target_column')")


if __name__ == "__main__":
    main()
