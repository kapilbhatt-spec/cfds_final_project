# Full pipeline: load -> split -> tune -> train -> evaluate -> save.

import json

import joblib
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CATEGORICAL_COLS, METRICS_PATH, MODEL_PATH, NUMERIC_COLS, RANDOM_STATE
from .data import load_data, split
from .features import FeatureBuilder
from .metrics import evaluate
from .models import MODELS
from .preprocessing import imputer, one_hot_encoder


def build_pipeline(model_name="hist_gb"):
    return Pipeline([
        ("impute_numeric", imputer(NUMERIC_COLS, strategy="median")),
        ("impute_categorical", imputer(CATEGORICAL_COLS, strategy="most_frequent")),
        ("features", FeatureBuilder()),
        ("encode", one_hot_encoder(CATEGORICAL_COLS)),
        ("scale", StandardScaler().set_output(transform="pandas")),
        ("model", MODELS[model_name]["estimator"]()),
    ])


def tune(pipeline, X, y, model_name, n_iter=10, cv=3):
    space = {f"model__{k}": v for k, v in MODELS[model_name]["params"].items()}
    search = RandomizedSearchCV(pipeline, space, n_iter=n_iter, cv=cv, scoring="roc_auc",
                                random_state=RANDOM_STATE, refit=False)
    search.fit(X, y)
    return search.best_params_, float(search.best_score_)


def run(model_name="hist_gb", n_iter=10, cv=3, tune_sample=50_000):
    X_train, X_test, y_train, y_test = split(load_data())

    # tune on a sample for speed, then train the best settings on all training rows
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


def save(pipeline, report):
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2))


def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Run `uv run python scripts/train.py` first.")
    return joblib.load(path)
