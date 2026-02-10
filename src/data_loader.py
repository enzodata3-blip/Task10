"""
Data loader: loads the California Housing dataset, applies basic cleaning,
and saves train/test splits to data/processed/ for reproducible runs.

California Housing features (all continuous):
  MedInc        - Median income in block group (10k USD)
  HouseAge      - Median house age in block group (years)
  AveRooms      - Average number of rooms per household
  AveBedrms     - Average number of bedrooms per household
  Population    - Block group population
  AveOccup      - Average number of household members
  Latitude      - Block group latitude
  Longitude     - Block group longitude
Target: MedHouseVal - Median house value (100k USD), capped at 5.0
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
RANDOM_STATE = 42


def load_raw() -> pd.DataFrame:
    """Fetch California Housing and return as a labelled DataFrame."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove statistical outliers that skew correlation estimates.

    Specifically:
    - AveRooms and AveBedrms can reach implausibly large values for tiny
      block groups (1-2 households). Cap at 99th percentile.
    - AveOccup above ~6 represents group quarters / unusual arrangements.
    - Population outliers at the extreme right tail.
    """
    df = df.copy()

    cap_cols = ["AveRooms", "AveBedrms", "AveOccup", "Population"]
    for col in cap_cols:
        upper = df[col].quantile(0.99)
        df[col] = df[col].clip(upper=upper)

    return df


def split_and_scale(
    df: pd.DataFrame,
    target_col: str = "MedHouseVal",
    test_size: float = 0.20,
) -> tuple:
    """
    Returns (X_train, X_test, y_train, y_test, scaler, feature_names).

    Scaling is fit ONLY on training data and applied to both splits to
    prevent data leakage.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train_raw),
        columns=X_train_raw.columns,
        index=X_train_raw.index,
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test_raw),
        columns=X_test_raw.columns,
        index=X_test_raw.index,
    )

    return X_train, X_test, y_train, y_test, scaler, list(X_train.columns)


def save_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Persist train/test splits so subsequent runs are bit-for-bit identical."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df["MedHouseVal"] = y_train
    test_df = X_test.copy()
    test_df["MedHouseVal"] = y_test

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)
    print(f"Saved splits -> {PROCESSED_DIR}/train.csv  ({len(train_df)} rows)")
    print(f"Saved splits -> {PROCESSED_DIR}/test.csv   ({len(test_df)} rows)")


def load_splits(target_col: str = "MedHouseVal") -> tuple:
    """Load previously saved splits from processed/."""
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].values
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].values

    return X_train, X_test, y_train, y_test


def prepare_dataset(save: bool = True) -> tuple:
    """Full prepare pipeline: load -> clean -> split -> scale -> (save)."""
    df = load_raw()
    df = clean(df)
    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(df)

    if save:
        save_splits(X_train, X_test, y_train, y_test)

    print(
        f"\nDataset ready  |  train: {X_train.shape}  "
        f"test: {X_test.shape}  features: {feature_names}"
    )
    return X_train, X_test, y_train, y_test, scaler, feature_names
