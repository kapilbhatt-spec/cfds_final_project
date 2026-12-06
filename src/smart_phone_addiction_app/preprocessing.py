"""Preprocessors: scikit-learn transformers that take and return DataFrames.

To add one, subclass `BaseEstimator, TransformerMixin`, learn state in `fit`
(attributes ending in `_`), never mutate the input in `transform`, and add
it as a step in `pipeline.build_pipeline`.
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Imputer(BaseEstimator, TransformerMixin):
    """Fill missing values in `columns` with a statistic learned on the training data.

    strategy: "median", "mean" or "most_frequent".
    """

    def __init__(self, columns: list[str], strategy: str = "median"):
        self.columns = columns
        self.strategy = strategy

    def fit(self, X: pd.DataFrame, y=None):
        data = X[self.columns]
        if self.strategy == "most_frequent":
            self.fill_values_ = data.mode().iloc[0]
        else:
            self.fill_values_ = data.agg(self.strategy)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(self.fill_values_)


class OneHotEncoder(BaseEstimator, TransformerMixin):
    """Replace each categorical column with one 0/1 column per level seen in fit.

    Levels not seen during fit are encoded as all zeros.
    """

    def __init__(self, columns: list[str]):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        self.categories_ = {c: sorted(X[c].dropna().unique()) for c in self.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        dummies = {
            f"{col}_{level}": (X[col] == level).astype(int)
            for col, levels in self.categories_.items()
            for level in levels
        }
        return X.drop(columns=self.columns).assign(**dummies)
