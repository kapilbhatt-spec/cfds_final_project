# Loading and splitting data.

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import FEATURE_COLS, NUMERIC_COLS, RANDOM_STATE, TARGET, TRAIN_PATH


def load_data(path=TRAIN_PATH):
    return pd.read_csv(path)


def to_frame(records):
    # list of dicts (e.g. API input) -> DataFrame, None becomes NaN
    return pd.DataFrame(records, columns=FEATURE_COLS).astype({c: float for c in NUMERIC_COLS})


def split(df, test_size=0.2):
    return train_test_split(df[FEATURE_COLS], df[TARGET], test_size=test_size,
                            stratify=df[TARGET], random_state=RANDOM_STATE)
