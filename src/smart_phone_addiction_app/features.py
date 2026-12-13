"""Feature builders.

Each feature is a function `DataFrame -> Series` registered with `@feature`.
It receives the imputed data (categoricals still as strings) and must not
mutate it. To add a feature, write a function here; `FeatureBuilder` picks
it up automatically.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import CATEGORIES

FeatureFn = Callable[[pd.DataFrame], pd.Series]
FEATURES: dict[str, FeatureFn] = {}


def feature(fn: FeatureFn) -> FeatureFn:
    """Register a feature function under its own name."""
    FEATURES[fn.__name__] = fn
    return fn


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """a / b, with 0 wherever b is 0."""
    return (a / b).replace([np.inf, -np.inf], np.nan).fillna(0.0)


@feature
def leisure_hours(df: pd.DataFrame) -> pd.Series:
    return df["social_media_hours"] + df["gaming_hours"]


@feature
def social_media_share(df: pd.DataFrame) -> pd.Series:
    return _safe_div(df["social_media_hours"], df["daily_screen_time_hours"])


@feature
def weekend_increase(df: pd.DataFrame) -> pd.Series:
    return df["weekend_screen_time"] - df["daily_screen_time_hours"]


@feature
def screen_sleep_ratio(df: pd.DataFrame) -> pd.Series:
    return _safe_div(df["daily_screen_time_hours"], df["sleep_hours"])


@feature
def notifications_per_open(df: pd.DataFrame) -> pd.Series:
    return _safe_div(df["notifications_per_day"], df["app_opens_per_day"])


@feature
def stress_score(df: pd.DataFrame) -> pd.Series:
    """Stress level as 0, 1, 2, ... following the order of its levels in config.CATEGORIES."""
    levels = CATEGORIES["stress_level"]
    return df["stress_level"].map({level: i for i, level in enumerate(levels)}).astype(float)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Add the selected features (all registered ones by default) as new columns."""

    def __init__(self, features: list[str] | None = None):
        self.features = features

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        names = self.features or list(FEATURES)
        return X.assign(**{name: FEATURES[name](X) for name in names})
