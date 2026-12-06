"""End-to-end pipeline: preprocess -> features -> split -> tune -> train -> evaluate -> save."""

import json

import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CATEGORICAL_COLS, METRICS_PATH, MODEL_PATH, NUMERIC_COLS, RANDOM_STATE, TRAIN_PATH
from .data import load_data, split
from .features import FeatureBuilder
from .metrics import evaluate
from .models import MODELS
from .preprocessing import Imputer, OneHotEncoder


def build_pipeline(model_name: str = "hist_gb") -> Pipeline:
    return Pipeline([
        ("impute_numeric", Imputer(NUMERIC_COLS, strategy="median")),
        ("impute_categorical", Imputer(CATEGORICAL_COLS, strategy="most_frequent")),
        ("features", FeatureBuilder()),
        ("encode", OneHotEncoder(CATEGORICAL_COLS)),
        ("scale", StandardScaler().set_output(transform="pandas")),
        ("model", MODELS[model_name]["estimator"]()),
    ])


def tune(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, model_name: str,
         n_iter: int = 10, cv: int = 3) -> tuple[dict, float]:
    """Randomized search with cross-validation. Returns (best_params, best_cv_roc_auc)."""
    space = {f"model__{k}": v for k, v in MODELS[model_name]["params"].items()}
    search = RandomizedSearchCV(
        pipeline, space, n_iter=n_iter, cv=cv, scoring="roc_auc",
        random_state=RANDOM_STATE, refit=False,
    )
    search.fit(X, y)
    return search.best_params_, float(search.best_score_)


def run(model_name: str = "hist_gb", n_iter: int = 10, cv: int = 3,
        tune_sample: int = 50_000, test_size: float = 0.2) -> dict:
    """Run the full pipeline, save the model and metrics, and return the report."""
    X_train, X_test, y_train, y_test = split(load_data(TRAIN_PATH), test_size=test_size)

    # Tune on a sample for speed, then refit the best configuration on the full train split.
    sample = X_train.sample(min(tune_sample, len(X_train)), random_state=RANDOM_STATE)
    pipeline = build_pipeline(model_name)
    best_params, cv_score = tune(pipeline, sample, y_train.loc[sample.index], model_name, n_iter, cv)
    pipeline.set_params(**best_params).fit(X_train, y_train)

    report = {
        "model": model_name,
        "best_params": best_params,
        "cv_roc_auc": round(cv_score, 4),
        "test_metrics": evaluate(y_test, pipeline.predict_proba(X_test)[:, 1]),
    }
    save(pipeline, report)
    return report


def save(pipeline: Pipeline, report: dict) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2, default=str))


def load_model(path=MODEL_PATH) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run `uv run python scripts/train.py` first.")
    return joblib.load(path)
