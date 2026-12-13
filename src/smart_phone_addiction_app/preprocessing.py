# Preprocessing steps for the scikit-learn pipeline.

from sklearn.base import BaseEstimator, TransformerMixin


class Imputer(BaseEstimator, TransformerMixin):
    # Fill missing values with the median, mean or most_frequent value from training.

    def __init__(self, columns, strategy="median"):
        self.columns = columns
        self.strategy = strategy

    def fit(self, X, y=None):
        data = X[self.columns]
        self.fill_values_ = data.mode().iloc[0] if self.strategy == "most_frequent" else data.agg(self.strategy)
        return self

    def transform(self, X):
        return X.fillna(self.fill_values_)


class OneHotEncoder(BaseEstimator, TransformerMixin):
    # One 0/1 column per category; unseen categories become all zeros.

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.categories_ = {c: sorted(X[c].dropna().unique()) for c in self.columns}
        return self

    def transform(self, X):
        dummies = {f"{c}_{v}": (X[c] == v).astype(int) for c, values in self.categories_.items() for v in values}
        return X.drop(columns=self.columns).assign(**dummies)
