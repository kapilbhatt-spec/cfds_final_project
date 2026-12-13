# Paths, column names and input ranges, used by the library, API and app.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

TARGET = "addicted_label"
RANDOM_STATE = 103454545

# column -> (min, max, default)
NUMERIC_RANGES = {
    "age": (18, 35, 27),
    "daily_screen_time_hours": (0, 15, 7.8),
    "social_media_hours": (0, 8, 2.3),
    "gaming_hours": (0, 4, 1.3),
    "work_study_hours": (0, 6, 2.2),
    "sleep_hours": (4, 9, 6.8),
    "notifications_per_day": (0, 250, 150),
    "app_opens_per_day": (0, 180, 104),
    "weekend_screen_time": (0, 18, 9.6),
}

# column -> allowed values
CATEGORIES = {
    "gender": ["Female", "Male", "Other"],
    "stress_level": ["Low", "Medium", "High"],
    "academic_work_impact": ["No", "Yes"],
}

NUMERIC_COLS = list(NUMERIC_RANGES)
CATEGORICAL_COLS = list(CATEGORIES)
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
