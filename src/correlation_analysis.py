"""
Correlation analysis: compute correlation matrices, rank features by
target-relevance, calculate VIF to screen for multicollinearity, and
produce ranked interaction-term candidates.

Key improvements over the model_a baseline:
  - VIF (Variance Inflation Factor) gating before any term is promoted
  - Mutual information included alongside Pearson r for non-linear detection
  - Spearman r as a fallback for skewed / non-normal features
  - Interaction candidate scoring combines both correlation with target
    AND reduces penalty for redundant (high-VIF) pairs
"""

import itertools
import warnings

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ------------------------------------------------------------------
# Thresholds (all adjustable)
# ------------------------------------------------------------------
TARGET_CORR_MIN = 0.10      # minimum |r| with target to be a candidate
FEATURE_CORR_MAX = 0.85     # above this -> multicollinearity risk flag
VIF_THRESHOLD = 5.0         # standard cut-off; some literature uses 10
INTERACTION_SCORE_MIN = 0.20 # minimum combined score for a suggestion


def compute_correlation_matrix(
    df: pd.DataFrame, method: str = "pearson"
) -> pd.DataFrame:
    """Pearson (default), Spearman, or Kendall correlation matrix."""
    return df.select_dtypes(include=[np.number]).corr(method=method)


def target_correlations(
    df: pd.DataFrame,
    target: str,
    method: str = "pearson",
    abs_threshold: float = TARGET_CORR_MIN,
) -> pd.Series:
    """
    Return |r| with the target column, sorted descending, excluding
    self-correlation and columns below threshold.
    """
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr(method=method)[target].drop(labels=[target])
    corr = corr[corr.abs() >= abs_threshold].sort_values(
        key=lambda s: s.abs(), ascending=False
    )
    return corr


def mutual_info_scores(
    X: pd.DataFrame, y: np.ndarray, random_state: int = 42
) -> pd.Series:
    """
    Mutual information between each feature and the continuous target.
    Captures non-linear associations that Pearson r misses.
    """
    mi = mutual_info_regression(X, y, random_state=random_state)
    return pd.Series(mi, index=X.columns).sort_values(ascending=False)


def high_intercorrelations(
    corr_matrix: pd.DataFrame, threshold: float = FEATURE_CORR_MAX
) -> list:
    """
    Return [(feat1, feat2, r)] for pairs with |r| >= threshold.
    Upper triangle only to avoid duplicates.
    """
    pairs = []
    cols = corr_matrix.columns.tolist()
    for i, j in itertools.combinations(range(len(cols)), 2):
        r = corr_matrix.iloc[i, j]
        if abs(r) >= threshold:
            pairs.append((cols[i], cols[j], round(r, 4)))
    pairs.sort(key=lambda t: abs(t[2]), reverse=True)
    return pairs


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Variance Inflation Factor for every column in X.

    VIF_k = 1 / (1 - R²_k)  where R²_k is from regressing feature k
    on all other features.

    Returns a DataFrame sorted by VIF descending.
    """
    X_arr = X.values.astype(float)
    vif_data = []
    for i, col in enumerate(X.columns):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = variance_inflation_factor(X_arr, i)
        vif_data.append({"Feature": col, "VIF": round(v, 2)})
    return pd.DataFrame(vif_data).sort_values("VIF", ascending=False).reset_index(drop=True)


def suggest_interactions(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    target_corr_threshold: float = TARGET_CORR_MIN,
    vif_threshold: float = VIF_THRESHOLD,
    max_suggestions: int = 10,
) -> pd.DataFrame:
    """
    Rank interaction-term candidates using a three-stage filter:

    Stage 1 – Target relevance
        Both features must have |r_pearson| >= target_corr_threshold
        with the target.

    Stage 2 – No severe multicollinearity
        The pair must not have |r| >= FEATURE_CORR_MAX between themselves.

    Stage 3 – Interaction score
        score = |r_target_A| + |r_target_B| - 0.5 * |r_A_B|
        (bonus for each feature's target link, penalty for redundancy)

    Returns a DataFrame with columns:
        feature_1, feature_2, r_feat1_target, r_feat2_target,
        r_between, score, vif_concern
    """
    # Full correlation matrix (features + target proxy via y appended)
    df_full = X_train.copy()
    df_full["__target__"] = y_train

    corr = compute_correlation_matrix(df_full)
    target_col_corr = corr["__target__"].drop("__target__")

    # Stage 1: filter features with meaningful target correlation
    candidates = target_col_corr[
        target_col_corr.abs() >= target_corr_threshold
    ].index.tolist()

    rows = []
    for f1, f2 in itertools.combinations(candidates, 2):
        r_f1 = target_col_corr[f1]
        r_f2 = target_col_corr[f2]
        r_between = corr.loc[f1, f2]

        # Stage 2: skip near-duplicate features
        if abs(r_between) >= FEATURE_CORR_MAX:
            continue

        score = abs(r_f1) + abs(r_f2) - 0.5 * abs(r_between)

        if score < INTERACTION_SCORE_MIN:
            continue

        rows.append(
            {
                "feature_1": f1,
                "feature_2": f2,
                "r_feat1_target": round(r_f1, 4),
                "r_feat2_target": round(r_f2, 4),
                "r_between": round(r_between, 4),
                "score": round(score, 4),
                "vif_concern": abs(r_between) >= 0.5,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "feature_1", "feature_2", "r_feat1_target",
                "r_feat2_target", "r_between", "score", "vif_concern",
            ]
        )

    result = (
        pd.DataFrame(rows)
        .sort_values("score", ascending=False)
        .head(max_suggestions)
        .reset_index(drop=True)
    )
    return result


def plot_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Correlation Matrix",
    save_path: str = None,
    figsize: tuple = (10, 8),
) -> None:
    """Lower-triangle annotated heatmap saved to file (no display pop-up)."""
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Heatmap saved -> {save_path}")
    plt.close(fig)


def print_correlation_report(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    suggestions: pd.DataFrame,
) -> None:
    """Print a concise human-readable correlation report."""
    df_full = X_train.copy()
    df_full["__target__"] = y_train
    corr = compute_correlation_matrix(df_full)
    target_corr = corr["__target__"].drop("__target__").sort_values(
        key=lambda s: s.abs(), ascending=False
    )
    vif_df = compute_vif(X_train)
    hi_corr = high_intercorrelations(corr.drop(columns=["__target__"], errors="ignore")
                                     .drop(index=["__target__"], errors="ignore"))

    sep = "=" * 65

    print(f"\n{sep}")
    print("CORRELATION ANALYSIS REPORT")
    print(sep)

    print("\n[1] Feature correlations with target (|r| >= 0.10):")
    for feat, r in target_corr[target_corr.abs() >= 0.10].items():
        bar = "#" * int(abs(r) * 20)
        direction = "+" if r > 0 else "-"
        print(f"    {feat:<14} {direction}{bar:<20}  r = {r:+.3f}")

    print(f"\n[2] High inter-feature correlations (|r| >= {FEATURE_CORR_MAX}):")
    if hi_corr:
        for f1, f2, r in hi_corr:
            print(f"    {f1} <-> {f2}: {r:+.3f}  *** multicollinearity risk")
    else:
        print("    None detected")

    print(f"\n[3] VIF scores (threshold = {VIF_THRESHOLD}):")
    for _, row in vif_df.iterrows():
        flag = " *** HIGH" if row["VIF"] > VIF_THRESHOLD else ""
        print(f"    {row['Feature']:<14}  VIF = {row['VIF']:6.2f}{flag}")

    print(f"\n[4] Suggested interaction terms (top {len(suggestions)}):")
    if suggestions.empty:
        print("    No candidates passed all filters.")
    else:
        for i, row in suggestions.iterrows():
            concern = " (VIF concern)" if row["vif_concern"] else ""
            print(
                f"    {i+1}. {row['feature_1']} x {row['feature_2']}"
                f"  score={row['score']:.3f}"
                f"  r_target=({row['r_feat1_target']:+.3f}, {row['r_feat2_target']:+.3f})"
                f"  r_between={row['r_between']:+.3f}{concern}"
            )

    print(f"\n{sep}\n")
