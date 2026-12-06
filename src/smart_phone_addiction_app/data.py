"""Loading and splitting data."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import FEATURE_COLS, NUMERIC_COLS, RANDOM_STATE, TARGET, TRAIN_PATH


def load_data(path: Path = TRAIN_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def to_frame(records: list[dict]) -> pd.DataFrame:
    """Turn raw records (e.g. API JSON) into a model-ready frame; None becomes NaN."""
    return pd.DataFrame(records, columns=FEATURE_COLS).astype({c: float for c in NUMERIC_COLS})


def split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test."""
    return train_test_split(
        df[FEATURE_COLS],
        df[TARGET],
        test_size=test_size,
        stratify=df[TARGET],
        random_state=random_state,
    )
