"""
Validation utilities for comparing R and Python outputs.

This module helps ensure that Python implementations produce
results consistent with the original R analysis.
"""

import pandas as pd
import numpy as np
from typing import Union, Tuple, Dict
from pathlib import Path


def load_r_csv(filepath: str) -> pd.DataFrame:
    """
    Load CSV file produced by R.

    R's write.csv() includes row names by default, so we need to
    handle them appropriately.

    Args:
        filepath: Path to CSV file

    Returns:
        DataFrame with R output
    """
    try:
        # Try loading with row names
        df = pd.read_csv(filepath, index_col=0)
    except Exception:
        # Fallback to standard loading
        df = pd.read_csv(filepath)

    return df


def compare_dataframes(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    tolerance: float = 1e-10,
    name1: str = "R",
    name2: str = "Python"
) -> Dict[str, any]:
    """
    Compare two DataFrames for equivalence.

    Args:
        df1: First DataFrame (typically R output)
        df2: Second DataFrame (typically Python output)
        tolerance: Numerical tolerance for floating point comparison
        name1: Name for first DataFrame (for reporting)
        name2: Name for second DataFrame (for reporting)

    Returns:
        Dictionary with comparison results
    """
    results = {
        'shapes_match': False,
        'columns_match': False,
        'values_match': False,
        'differences': {},
        'summary': ""
    }

    print(f"\nComparing {name1} vs {name2} DataFrames")
    print("=" * 60)

    # Check shapes
    if df1.shape == df2.shape:
        results['shapes_match'] = True
        print(f"✓ Shapes match: {df1.shape}")
    else:
        results['shapes_match'] = False
        print(f"✗ Shapes differ: {name1}={df1.shape}, {name2}={df2.shape}")
        results['differences']['shapes'] = (df1.shape, df2.shape)
        results['summary'] = "DataFrames have different shapes"
        return results

    # Check columns
    cols1 = set(df1.columns)
    cols2 = set(df2.columns)

    if cols1 == cols2:
        results['columns_match'] = True
        print(f"✓ Columns match: {len(cols1)} columns")
    else:
        results['columns_match'] = False
        only_in_1 = cols1 - cols2
        only_in_2 = cols2 - cols1
        if only_in_1:
            print(f"✗ Columns only in {name1}: {only_in_1}")
        if only_in_2:
            print(f"✗ Columns only in {name2}: {only_in_2}")
        results['differences']['columns'] = {
            f'only_in_{name1}': list(only_in_1),
            f'only_in_{name2}': list(only_in_2)
        }
        results['summary'] = "DataFrames have different columns"
        return results

    # Check values
    try:
        # Align DataFrames
        df1_sorted = df1.sort_index(axis=0).sort_index(axis=1)
        df2_sorted = df2.sort_index(axis=0).sort_index(axis=1)

        # Compare numeric values
        if np.allclose(df1_sorted.values, df2_sorted.values, atol=tolerance, equal_nan=True):
            results['values_match'] = True
            print(f"✓ Values match within tolerance: {tolerance}")

            # Report max difference
            max_diff = np.nanmax(np.abs(df1_sorted.values - df2_sorted.values))
            print(f"  Maximum absolute difference: {max_diff:.2e}")
            results['max_difference'] = float(max_diff)
        else:
            results['values_match'] = False
            diff = np.abs(df1_sorted.values - df2_sorted.values)
            max_diff = np.nanmax(diff)
            max_loc = np.unravel_index(np.nanargmax(diff), diff.shape)

            print(f"✗ Values differ beyond tolerance: {tolerance}")
            print(f"  Maximum absolute difference: {max_diff:.2e}")
            print(f"  Location of max difference: row {max_loc[0]}, col {max_loc[1]}")

            results['differences']['max_difference'] = float(max_diff)
            results['differences']['max_location'] = max_loc
            results['summary'] = f"Values differ (max diff: {max_diff:.2e})"
            return results

    except Exception as e:
        print(f"✗ Error comparing values: {e}")
        results['summary'] = f"Error during comparison: {e}"
        return results

    # Success
    results['summary'] = "DataFrames are equivalent"
    print("=" * 60)
    print("✓ DataFrames are equivalent!\n")

    return results


def compare_results(
    r_output: str,
    py_output: str,
    tolerance: float = 1e-10
) -> bool:
    """
    Compare R and Python analysis results.

    Args:
        r_output: Path to R output file (CSV)
        py_output: Path to Python output file (CSV)
        tolerance: Numerical tolerance for comparison

    Returns:
        True if results match, False otherwise
    """
    print(f"\nValidating Python implementation against R reference")
    print(f"R output:     {r_output}")
    print(f"Python output: {py_output}")

    # Load files
    try:
        r_df = load_r_csv(r_output)
        py_df = pd.read_csv(py_output, index_col=0)
    except Exception as e:
        print(f"✗ Error loading files: {e}")
        return False

    # Compare
    results = compare_dataframes(r_df, py_df, tolerance=tolerance, name1="R", name2="Python")

    return results['values_match']


def validate_correlation_matrix(
    corr_matrix: pd.DataFrame,
    strict: bool = True
) -> Tuple[bool, list]:
    """
    Validate that a correlation matrix is properly formed.

    Args:
        corr_matrix: Correlation matrix to validate
        strict: If True, enforce strict requirements (symmetric, diagonal=1)

    Returns:
        (is_valid, list_of_issues)
    """
    issues = []

    # Check if square
    if corr_matrix.shape[0] != corr_matrix.shape[1]:
        issues.append("Matrix is not square")

    # Check if symmetric
    if not np.allclose(corr_matrix.values, corr_matrix.values.T, atol=1e-10):
        issues.append("Matrix is not symmetric")

    # Check if diagonal is 1
    diagonal = np.diag(corr_matrix.values)
    if not np.allclose(diagonal, 1.0, atol=1e-10):
        issues.append(f"Diagonal values are not 1.0 (found: {diagonal})")

    # Check if values are in [-1, 1]
    if np.any(corr_matrix.values < -1) or np.any(corr_matrix.values > 1):
        issues.append("Some values are outside [-1, 1] range")

    # Check for NaN values
    if corr_matrix.isna().any().any():
        nan_count = corr_matrix.isna().sum().sum()
        if strict:
            issues.append(f"Matrix contains {nan_count} NaN values")
        else:
            print(f"⚠ Warning: Matrix contains {nan_count} NaN values")

    is_valid = len(issues) == 0

    if is_valid:
        print("✓ Correlation matrix is valid")
    else:
        print("✗ Correlation matrix has issues:")
        for issue in issues:
            print(f"  - {issue}")

    return is_valid, issues


def compare_model_metrics(
    r_metrics: Dict[str, float],
    py_metrics: Dict[str, float],
    tolerance: float = 0.01
) -> bool:
    """
    Compare model evaluation metrics from R and Python.

    Args:
        r_metrics: Dictionary of metrics from R
        py_metrics: Dictionary of metrics from Python
        tolerance: Acceptable difference in metrics

    Returns:
        True if metrics match within tolerance
    """
    print("\nComparing Model Metrics")
    print("=" * 60)

    all_match = True

    # Get common metrics
    common_metrics = set(r_metrics.keys()) & set(py_metrics.keys())

    for metric in sorted(common_metrics):
        r_value = r_metrics[metric]
        py_value = py_metrics[metric]
        diff = abs(r_value - py_value)

        match = diff <= tolerance

        status = "✓" if match else "✗"
        print(f"{status} {metric:15s}: R={r_value:.6f}, Python={py_value:.6f}, diff={diff:.6f}")

        if not match:
            all_match = False

    print("=" * 60)

    if all_match:
        print("✓ All metrics match within tolerance!\n")
    else:
        print(f"✗ Some metrics differ by more than {tolerance}\n")

    return all_match


if __name__ == "__main__":
    print("Validation Utilities")
    print("\nExample usage:")
    print("""
from utils.validation import compare_results

# Compare correlation matrices
compare_results(
    r_output='reference/r_outputs/correlation_matrix.csv',
    py_output='analysis/results/correlation_matrix.csv',
    tolerance=1e-10
)

# Validate correlation matrix
from utils.validation import validate_correlation_matrix
is_valid, issues = validate_correlation_matrix(corr_matrix)
    """)
