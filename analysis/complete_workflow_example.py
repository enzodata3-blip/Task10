"""
Complete ML Optimization Workflow Example

This script demonstrates the full workflow from correlation analysis
to model training with interaction terms.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.correlation_analysis import (
    compute_correlation_matrix,
    suggest_interaction_terms,
    create_interaction_features
)
from models.train_model import ModelTrainer
from analysis.correlation_study import analyze_correlations


def run_complete_workflow(
    df: pd.DataFrame,
    target_column: str,
    model_type: str = 'linear',
    test_size: float = 0.2,
    use_interactions: bool = True
):
    """
    Run complete ML optimization workflow.

    Steps:
    1. Baseline model without interaction terms
    2. Correlation analysis to identify interactions
    3. Enhanced model with interaction terms
    4. Compare performance

    Args:
        df: Input DataFrame
        target_column: Name of target variable
        model_type: Type of model to train
        test_size: Proportion for test set
        use_interactions: Whether to add interaction terms

    Returns:
        Dictionary with results from both models
    """
    print("\n" + "="*80)
    print("COMPLETE ML OPTIMIZATION WORKFLOW")
    print("="*80)

    results = {
        'baseline': {},
        'enhanced': {},
        'comparison': {}
    }

    # =========================================================================
    # STEP 1: Baseline Model (No Interaction Terms)
    # =========================================================================
    print("\n" + "-"*80)
    print("STEP 1: BASELINE MODEL (No Interaction Terms)")
    print("-"*80)

    trainer_baseline = ModelTrainer(random_state=42)

    # Prepare data
    X_train, X_test, y_train, y_test = trainer_baseline.prepare_data(
        df.copy(),
        target_column=target_column,
        test_size=test_size,
        interaction_pairs=None  # No interactions
    )

    # Train baseline model
    trainer_baseline.train_model(X_train, y_train, model_type=model_type)

    # Evaluate baseline
    baseline_results = trainer_baseline.evaluate(
        X_train, y_train, X_test, y_test, plot_results=True
    )

    results['baseline'] = {
        'trainer': trainer_baseline,
        'metrics': baseline_results['metrics'],
        'overfitting': baseline_results['overfitting_analysis']
    }

    baseline_test_r2 = baseline_results['metrics'][
        baseline_results['metrics']['Metric'] == 'R2'
    ]['Test'].values[0]

    print(f"\n✓ Baseline {model_type.upper()} Model Test R²: {baseline_test_r2:.4f}")

    # =========================================================================
    # STEP 2: Correlation Analysis
    # =========================================================================
    if not use_interactions:
        print("\n⚠ Skipping interaction terms as requested")
        return results

    print("\n" + "-"*80)
    print("STEP 2: CORRELATION ANALYSIS & INTERACTION TERM IDENTIFICATION")
    print("-"*80)

    # Run correlation analysis
    correlation_results = analyze_correlations(
        df,
        target_column=target_column,
        output_dir="analysis/results"
    )

    # Get suggested interactions
    suggested_interactions = correlation_results.get('suggested_interactions', [])

    if not suggested_interactions:
        print("\n⚠ No interaction terms suggested - stopping workflow")
        return results

    # Extract top 5 interaction pairs
    top_interactions = [
        (feat1, feat2)
        for feat1, feat2, _ in suggested_interactions[:5]
    ]

    print(f"\nSelected {len(top_interactions)} interaction terms for enhanced model:")
    for i, (f1, f2) in enumerate(top_interactions, 1):
        print(f"  {i}. {f1} × {f2}")

    # =========================================================================
    # STEP 3: Enhanced Model (With Interaction Terms)
    # =========================================================================
    print("\n" + "-"*80)
    print("STEP 3: ENHANCED MODEL (With Interaction Terms)")
    print("-"*80)

    trainer_enhanced = ModelTrainer(random_state=42)

    # Prepare data WITH interaction terms
    X_train_enh, X_test_enh, y_train_enh, y_test_enh = trainer_enhanced.prepare_data(
        df.copy(),
        target_column=target_column,
        test_size=test_size,
        interaction_pairs=top_interactions
    )

    # Train enhanced model
    trainer_enhanced.train_model(X_train_enh, y_train_enh, model_type=model_type)

    # Evaluate enhanced model
    enhanced_results = trainer_enhanced.evaluate(
        X_train_enh, y_train_enh, X_test_enh, y_test_enh, plot_results=True
    )

    results['enhanced'] = {
        'trainer': trainer_enhanced,
        'metrics': enhanced_results['metrics'],
        'overfitting': enhanced_results['overfitting_analysis'],
        'interactions_used': top_interactions
    }

    enhanced_test_r2 = enhanced_results['metrics'][
        enhanced_results['metrics']['Metric'] == 'R2'
    ]['Test'].values[0]

    print(f"\n✓ Enhanced {model_type.upper()} Model Test R²: {enhanced_test_r2:.4f}")

    # =========================================================================
    # STEP 4: Compare Performance
    # =========================================================================
    print("\n" + "-"*80)
    print("STEP 4: PERFORMANCE COMPARISON")
    print("-"*80)

    # Calculate improvement
    r2_improvement = enhanced_test_r2 - baseline_test_r2
    percent_improvement = (r2_improvement / abs(baseline_test_r2)) * 100

    comparison_summary = {
        'baseline_r2': baseline_test_r2,
        'enhanced_r2': enhanced_test_r2,
        'r2_improvement': r2_improvement,
        'percent_improvement': percent_improvement,
        'interactions_added': len(top_interactions)
    }

    results['comparison'] = comparison_summary

    print("\n" + "="*80)
    print("PERFORMANCE SUMMARY")
    print("="*80)
    print(f"Baseline Model Test R²:     {baseline_test_r2:.4f}")
    print(f"Enhanced Model Test R²:     {enhanced_test_r2:.4f}")
    print(f"R² Improvement:             {r2_improvement:+.4f}")
    print(f"Percent Improvement:        {percent_improvement:+.2f}%")
    print(f"Interaction Terms Added:    {len(top_interactions)}")
    print("="*80)

    if r2_improvement > 0:
        print("\n✓ SUCCESS: Enhanced model with interaction terms performs better!")
    elif r2_improvement > -0.01:
        print("\n⚠ NEUTRAL: Performance is similar - interaction terms may not be necessary")
    else:
        print("\n✗ WARNING: Baseline model performs better - interaction terms may be causing overfitting")

    print("\n" + "="*80)
    print("WORKFLOW COMPLETE")
    print("="*80 + "\n")

    return results


def main():
    """
    Example usage instructions.
    """
    print("Complete Workflow Example Script")
    print("\nThis demonstrates the full ML optimization workflow:")
    print("1. Train baseline model")
    print("2. Perform correlation analysis")
    print("3. Train enhanced model with interaction terms")
    print("4. Compare performance")
    print("\nUsage:")
    print("""
import pandas as pd
from analysis.complete_workflow_example import run_complete_workflow

# Load your data
df = pd.read_csv('data/processed/your_data.csv')

# Run complete workflow
results = run_complete_workflow(
    df,
    target_column='your_target',
    model_type='linear',
    test_size=0.2,
    use_interactions=True
)

# Access results
print("Baseline R²:", results['comparison']['baseline_r2'])
print("Enhanced R²:", results['comparison']['enhanced_r2'])
print("Improvement:", results['comparison']['r2_improvement'])
    """)


if __name__ == "__main__":
    main()
