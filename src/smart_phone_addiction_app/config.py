"""Single source of truth for paths, column names and input ranges.

Every other module (library, API, frontend) reads from here, so adding or
renaming a column only needs a change in this file.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
SUBMISSION_PATH = MODELS_DIR / "submission.csv"

ID_COL = "id"
TARGET = "addicted_label"
RANDOM_STATE = 42

# numeric column -> (min, max, default). Bounds cover train.csv + test.csv;
# the API validates against them and the UI uses them for its inputs.
NUMERIC_RANGES: dict[str, tuple[float, float, float]] = {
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

# categorical column -> allowed levels
CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male", "Other"],
    "stress_level": ["Low", "Medium", "High"],
    "academic_work_impact": ["No", "Yes"],
}

NUMERIC_COLS = list(NUMERIC_RANGES)
CATEGORICAL_COLS = list(CATEGORIES)
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
