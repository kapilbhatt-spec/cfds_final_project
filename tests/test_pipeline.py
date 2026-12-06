import pytest

from smart_phone_addiction_app.config import FEATURE_COLS, TARGET
from smart_phone_addiction_app.metrics import LABEL_METRICS, PROBA_METRICS, evaluate
from smart_phone_addiction_app.models import MODELS
from smart_phone_addiction_app.pipeline import build_pipeline, tune


@pytest.mark.parametrize("model_name", list(MODELS))
def test_pipeline_trains_and_predicts(synthetic_df, model_name):
    X, y = synthetic_df[FEATURE_COLS], synthetic_df[TARGET]
    proba = build_pipeline(model_name).fit(X, y).predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert evaluate(y, proba)["roc_auc"] > 0.9


def test_tune_returns_params_from_search_space(synthetic_df):
    X, y = synthetic_df[FEATURE_COLS], synthetic_df[TARGET]
    params, score = tune(build_pipeline("logistic_regression"), X, y, "logistic_regression", n_iter=2, cv=2)
    assert params["model__C"] in MODELS["logistic_regression"]["params"]["C"]
    assert 0 <= score <= 1


def test_evaluate_reports_every_metric():
    scores = evaluate([0, 1, 1, 0], [0.1, 0.9, 0.6, 0.4])
    assert set(scores) == set(PROBA_METRICS) | set(LABEL_METRICS)
    assert scores["accuracy"] == 1.0
