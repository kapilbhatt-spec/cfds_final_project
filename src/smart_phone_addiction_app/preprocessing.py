# Preprocessing steps for the scikit-learn pipeline, built from scikit-learn's own transformers.

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder


def on_columns(transformer, columns):
    # Apply `transformer` to `columns` only. Other columns pass through unchanged, and the
    # output stays a DataFrame with the original column names (later steps look columns up by name).
    return ColumnTransformer([("step", transformer, columns)], remainder="passthrough",
                             verbose_feature_names_out=False).set_output(transform="pandas")


def imputer(columns, strategy="median"):
    # Fill missing values with the median, mean or most_frequent value learned in fit.
    return on_columns(SimpleImputer(strategy=strategy), columns)


def one_hot_encoder(columns):
    # One 0/1 column per category; categories not seen in fit become all zeros.
    return on_columns(OneHotEncoder(handle_unknown="ignore", sparse_output=False), columns)
