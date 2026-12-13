# Feature engineering. To add a feature, write a function with @feature.

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .config import CATEGORIES

FEATURES = {}


def feature(fn):
    FEATURES[fn.__name__] = fn
    return fn


def _safe_div(a, b):
    return (a / b).replace([np.inf, -np.inf], np.nan).fillna(0.0)


@feature
def leisure_hours(df):
    return df["social_media_hours"] + df["gaming_hours"]


@feature
def social_media_share(df):
    return _safe_div(df["social_media_hours"], df["daily_screen_time_hours"])


@feature
def weekend_increase(df):
    return df["weekend_screen_time"] - df["daily_screen_time_hours"]


@feature
def screen_sleep_ratio(df):
    return _safe_div(df["daily_screen_time_hours"], df["sleep_hours"])


@feature
def notifications_per_open(df):
    return _safe_div(df["notifications_per_day"], df["app_opens_per_day"])


@feature
def stress_score(df):
    # Low / Medium / High -> 0 / 1 / 2
    order = {level: i for i, level in enumerate(CATEGORIES["stress_level"])}
    return df["stress_level"].map(order).astype(float)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    # Adds the chosen features (all by default) as new columns.

    def __init__(self, features=None):
        self.features = features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        names = self.features or list(FEATURES)
        return X.assign(**{name: FEATURES[name](X) for name in names})
