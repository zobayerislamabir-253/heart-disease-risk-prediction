from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import TARGET_CANDIDATES, RANDOM_STATE, TEST_SIZE


def load_dataset(csv_path: str | Path, target_column: str | None = None):
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put your CSV at data/heart.csv."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("The CSV file contains no rows.")

    # Remove columns that contain no values at all.
    df = df.dropna(axis=1, how="all")

    if target_column is None:
        target_column = next(
            (name for name in TARGET_CANDIDATES if name in df.columns), None
        )
    if target_column is None:
        raise ValueError(
            "Could not identify the target column. Expected 'TenYearCHD' or "
            "'target'. Run: python train.py --target YOUR_COLUMN"
        )
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' is not in the CSV.")

    # Rows without a known label cannot be used for supervised training.
    df = df.dropna(subset=[target_column]).copy()
    X = df.drop(columns=[target_column])
    y = df[target_column]

    if X.shape[1] == 0:
        raise ValueError("No feature columns remain after removing the target.")
    if y.nunique() < 2:
        raise ValueError("The target must contain at least two classes.")

    # Convert numeric-looking object columns where possible.
    for col in X.columns:
        if X[col].dtype == "object":
            converted = pd.to_numeric(X[col], errors="coerce")
            if converted.notna().sum() >= max(1, int(0.8 * X[col].notna().sum())):
                X[col] = converted

    # Ensure binary/string labels are handled consistently by sklearn.
    return X, y, target_column


def split_dataset(X, y):
    stratify = y if y.value_counts().min() >= 2 else None
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify
    )
