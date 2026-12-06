import numpy as np
import pandas as pd
import pytest

from smart_phone_addiction_app.config import CATEGORIES, NUMERIC_RANGES, TARGET


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """A tiny hand-written frame with missing values, same columns as the dataset."""
    return pd.DataFrame({
        "age": [20.0, np.nan, 30.0, 25.0],
        "daily_screen_time_hours": [8.0, 4.0, np.nan, 0.0],
        "social_media_hours": [2.0, 1.0, 3.0, np.nan],
        "gaming_hours": [1.0, 0.0, np.nan, 2.0],
        "work_study_hours": [2.0, 3.0, 1.0, np.nan],
        "sleep_hours": [8.0, 6.0, 7.0, 5.0],
        "notifications_per_day": [100.0, 50.0, np.nan, 200.0],
        "app_opens_per_day": [50.0, 25.0, 100.0, 0.0],
        "weekend_screen_time": [10.0, 5.0, 9.0, np.nan],
        "gender": ["Male", "Female", np.nan, "Female"],
        "stress_level": ["Low", "High", "Medium", np.nan],
        "academic_work_impact": ["Yes", np.nan, "No", "No"],
    })


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Random rows within the configured ranges, with a learnable target."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({c: rng.uniform(lo, hi, n) for c, (lo, hi, _) in NUMERIC_RANGES.items()})
    for col, levels in CATEGORIES.items():
        df[col] = rng.choice(levels, n)
    df[TARGET] = (df["daily_screen_time_hours"] > 7).astype(int)
    df.loc[::7, "age"] = np.nan  # some missing values
    return df
