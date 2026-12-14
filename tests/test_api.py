import pytest
from fastapi.testclient import TestClient

import api.main as api
from smart_phone_addiction_app.config import CATEGORIES, FEATURE_COLS, NUMERIC_RANGES, TARGET
from smart_phone_addiction_app.metrics import THRESHOLD
from smart_phone_addiction_app.pipeline import build_pipeline, load_model

JSON = {"Content-Type": "application/json"}

def records(df):
    # DataFrame rows as JSON-ready dicts: missing values are sent as null, like a real client would.
    return df[FEATURE_COLS].astype(object).where(df[FEATURE_COLS].notna(), None).to_dict(orient="records")


@pytest.fixture
def client(synthetic_df, monkeypatch):
    # API client backed by a small model trained on synthetic data (no files needed).
    model = build_pipeline("logistic_regression").fit(synthetic_df[FEATURE_COLS], synthetic_df[TARGET])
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


def test_null_is_treated_as_missing(client):
    nulls = client.post("/predict", json=dict.fromkeys(FEATURE_COLS)).json()
    assert nulls == client.post("/predict", json={}).json()


def test_predict_rejects_invalid_input(client):
    assert client.post("/predict", json={"age": 200}).status_code == 422
    assert client.post("/predict", json={"gender": "Robot"}).status_code == 422
    assert client.post("/predict", json={"age": "twenty"}).status_code == 422
    assert client.post("/predict", json={"gaming_hours": True}).status_code == 422  # not read as 1
    assert client.post("/predict", json={"age": "22"}).status_code == 422  # numbers are not sent as text
    assert client.post("/predict", json={"gender": "male"}).status_code == 422  # levels are case-sensitive


@pytest.mark.parametrize("path, body", [("/predict", '{"age": NaN}'), ("/predict/batch", '[{"age": NaN}]')])
def test_non_finite_numbers_return_422(client, path, body):
    # JSON has no NaN/Infinity, but Python's parser accepts them: they must be a 422, not a 500.
    response = client.post(path, content=body, headers=JSON)
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "finite_number"


@pytest.mark.parametrize("field", ["sleep_hour", TARGET])
def test_unknown_fields_are_rejected(client, field):
    response = client.post("/predict", json={field: 1})
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "extra_forbidden"
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_response_has_exactly_the_documented_fields(client, synthetic_df):
    points = records(synthetic_df.iloc[:50])
    predictions = client.post("/predict/batch", json=points).json()
    assert {p["addicted_label"] for p in predictions} == {0, 1}  # both sides of the threshold are checked
    for p in predictions:
        assert set(p) == {"probability", "addicted_label"}
        assert 0 <= p["probability"] <= 1
        assert p["addicted_label"] == int(p["probability"] >= THRESHOLD)


def test_predict_batch_matches_single_predictions(client, synthetic_df):
    points = synthetic_df[FEATURE_COLS].iloc[1:4].to_dict(orient="records")
    batch = client.post("/predict/batch", json=points).json()
    single = [client.post("/predict", json=p).json() for p in points]
    assert [b["addicted_label"] for b in batch] == [s["addicted_label"] for s in single]
    assert [b["probability"] for b in batch] == pytest.approx([s["probability"] for s in single])


def test_predict_batch_keeps_input_order(client, synthetic_df):
    points = records(synthetic_df.iloc[:20])
    forward = client.post("/predict/batch", json=points).json()
    backward = client.post("/predict/batch", json=points[::-1]).json()
    assert len({p["probability"] for p in forward}) > 1  # otherwise order would not be visible
    assert backward == forward[::-1]


def test_predict_batch_rejects_empty_list(client):
    assert client.post("/predict/batch", json=[]).status_code == 422


def test_predict_batch_size_limit(client):
    full = client.post("/predict/batch", json=[{}] * api.MAX_BATCH)
    assert full.status_code == 200
    assert len(full.json()) == api.MAX_BATCH
    assert client.post("/predict/batch", json=[{}] * (api.MAX_BATCH + 1)).status_code == 422


def test_predict_batch_is_all_or_nothing(client):
    response = client.post("/predict/batch", json=[{"age": 20}, {"age": 200}])
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", 1, "age"]  # points at the bad datapoint


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_docs_schema_matches_config(client):
    # /docs is the published contract: it must show the same rules the API enforces.
    schema = client.get("/openapi.json").json()["components"]["schemas"]["Datapoint"]
    fields = schema["properties"]
    assert schema["additionalProperties"] is False
    for column, (lo, hi, _) in NUMERIC_RANGES.items():
        number = fields[column]["anyOf"][0]
        assert (number["minimum"], number["maximum"]) == (lo, hi)
    for column, levels in CATEGORIES.items():
        assert fields[column]["anyOf"][0]["enum"] == levels


def test_api_does_not_start_without_a_model(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "load_model", lambda: load_model(tmp_path / "missing.joblib"))
    with pytest.raises(FileNotFoundError, match="train.py"), TestClient(api.app):
        pass
