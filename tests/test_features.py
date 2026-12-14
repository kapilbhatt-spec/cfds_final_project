import pytest
import pandas as pd

from smart_phone_addiction_app.features import FEATURES, FeatureBuilder


@pytest.mark.parametrize(
    ("name", "row", "expected"),
    [
        ("leisure_hours", 0, 3.0),            # 2 + 1
        ("social_media_share", 0, 0.25),      # 2 / 8
        ("weekend_increase", 0, 2.0),         # 10 - 8
        ("screen_sleep_ratio", 0, 1.0),       # 8 / 8
        ("screen_sleep_ratio", 1, 4 / 6),     # 4hr / 6hr (screen time != sleep test)
        ("notifications_per_open", 0, 2.0),   # 100 / 50
        ("stress_score", 1, 2.0),             # High
        ("stress_score", 2, 1.0),             # Test Meduim
        ("stress_score", 0, 0.0),             # Test Low
    ],
)
def test_feature_values(raw_df, name, row, expected):
    assert FEATURES[name](raw_df).iloc[row] == pytest.approx(expected)


def test_division_by_zero_gives_zero(raw_df):
    assert FEATURES["notifications_per_open"](raw_df).iloc[3] == 0.0   # 200 / 0
    assert FEATURES["social_media_share"](raw_df).iloc[3] == 0.0       # NaN / 0


def test_at_least_five_features_registered():
    assert len(FEATURES) >= 5


def test_feature_builder_adds_all_features_by_default(raw_df):
    out = FeatureBuilder().fit_transform(raw_df)
    assert set(FEATURES) <= set(out.columns)
    assert len(out.columns) == len(raw_df.columns) + len(FEATURES)


def test_feature_builder_selects_subset_without_mutating_input(raw_df):
    columns_before = list(raw_df.columns)
    out = FeatureBuilder(["leisure_hours"]).fit_transform(raw_df)
    assert list(out.columns) == columns_before + ["leisure_hours"]
    assert list(raw_df.columns) == columns_before

def test_feature_negative_weekend_increase():
    df = pd.DataFrame({
    "daily_screen_time_hours": [8.0],
    "weekend_screen_time": [5.0],
    })
    assert FEATURES["weekend_increase"](df).iloc[0] == -3.0