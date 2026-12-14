import pytest
from fastapi.testclient import TestClient

from smart_phone_addiction_app.config import FEATURE_COLS, TARGET
from smart_phone_addiction_app.pipeline import build_pipeline


@pytest.fixture
def client(synthetic_df, monkeypatch):
    # API client backed by a small model trained on synthetic data (no files needed).
    model = build_pipeline("logistic_regression").fit(synthetic_df[FEATURE_COLS], synthetic_df[TARGET])
    import api.main as api

    monkeypatch.setattr(api, "load_model", lambda: model)
    with TestClient(api.app) as test_client:
        yield test_client


def test_predict_full_datapoint(client, synthetic_df):
    payload = synthetic_df[FEATURE_COLS].iloc[1].to_dict()
    body = client.post("/predict", json={"id": 1, **payload}).json()
    assert 0 <= body["probability"] <= 1
    assert body["addicted_label"] in (0, 1)


def test_predict_with_missing_values(client):
    response = client.post("/predict", json={"age": 22, "gender": "Male"})
    assert response.status_code == 200


def test_predict_rejects_invalid_input(client):
    assert client.post("/predict", json={"age": 200}).status_code == 422
    assert client.post("/predict", json={"gender": "Robot"}).status_code == 422


def test_predict_batch_matches_single_predictions(client, synthetic_df):
    points = synthetic_df[FEATURE_COLS].iloc[1:4].to_dict(orient="records")
    batch = client.post("/predict/batch", json=points).json()
    single = [client.post("/predict", json=p).json() for p in points]
    assert [b["addicted_label"] for b in batch] == [s["addicted_label"] for s in single]
    assert [b["probability"] for b in batch] == pytest.approx([s["probability"] for s in single])


def test_predict_batch_rejects_empty_list(client):
    assert client.post("/predict/batch", json=[]).status_code == 422
