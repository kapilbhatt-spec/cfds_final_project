import pandas as pd

from smart_phone_addiction_app.config import CATEGORICAL_COLS, NUMERIC_COLS
from smart_phone_addiction_app.preprocessing import imputer, one_hot_encoder


def test_median_imputer_fills_numeric_with_train_median(raw_df):
    out = imputer(NUMERIC_COLS, "median").fit_transform(raw_df)
    assert out[NUMERIC_COLS].notna().all().all()
    assert out.loc[1, "age"] == 25.0  # median of 20, 30, 25


# Missing ages are replaced with the mean learned from raw_df
def test_imputer_uses_statistics_learned_in_fit(raw_df):
    fitted = imputer(["age"], "mean").fit(raw_df[["age"]])
    new = pd.DataFrame({"age": [None]})
    assert fitted.transform(new).loc[0, "age"] == 25.0

# Tests Imputer with median strategy
def test_imputer_uses_training_median():
    # df with median 21.0
    training_df = pd.DataFrame({"age": [18.0, 21.0, 33.0]})
    fitted = imputer(["age"], "median").fit(training_df)
    # df with one missing age: it must get the training median (21.0), not this df's median (31.0)
    second_df = pd.DataFrame({"age": [None, 30.0, 32.0]})
    result = fitted.transform(second_df)
    assert result.loc[0, "age"] == 21.0
    assert result.loc[1, "age"] == 30.0

def test_most_frequent_imputer_fills_categoricals(raw_df):
    out = imputer(CATEGORICAL_COLS, "most_frequent").fit_transform(raw_df)
    assert out[CATEGORICAL_COLS].notna().all().all()
    assert out.loc[2, "gender"] == "Female"
    assert out.loc[1, "academic_work_impact"] == "No"


def test_imputer_keeps_other_columns_and_does_not_mutate_input(raw_df):
    before = raw_df.copy()
    out = imputer(NUMERIC_COLS).fit_transform(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)
    assert set(out.columns) == set(raw_df.columns)
    pd.testing.assert_series_equal(out["gender"], raw_df["gender"], check_dtype=False)


def test_one_hot_encoder_replaces_columns_with_dummies(raw_df):
    out = one_hot_encoder(["gender"]).fit_transform(raw_df)
    assert "gender" not in out
    assert {"gender_Female", "gender_Male"} <= set(out.columns)
    assert out["gender_Female"].tolist() == [0, 1, 0, 1]


def test_one_hot_encoder_unseen_level_is_all_zeros(raw_df):
    encoder = one_hot_encoder(["gender"]).fit(raw_df[["gender"]])
    out = encoder.transform(pd.DataFrame({"gender": ["Other"]}))
    assert out.sum(axis=1).item() == 0
