# Prediction API: uv run uvicorn api.main:app --reload
# The contract (fields, ranges, levels, threshold, batch size) is generated from the library,
# so the schema shown at /docs always matches what the API accepts.

import math
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from smart_phone_addiction_app.config import CATEGORIES, NUMERIC_RANGES
from smart_phone_addiction_app.data import to_frame
from smart_phone_addiction_app.metrics import THRESHOLD
from smart_phone_addiction_app.pipeline import load_model

MAX_BATCH = 1000

DESCRIPTION = f"""
Predicts whether a person is addicted to their smartphone from their usage habits.

- Every input field is optional. Missing values are filled by the trained pipeline
  (median for numbers, most frequent level for categories).
- Numbers must be JSON numbers (not `true` or `"22"`), finite, and inside the documented range.
  Categories are case-sensitive.
- Unknown fields are rejected. `id` is accepted and ignored.
- `addicted_label` is 1 when `probability` ≥ {THRESHOLD}, otherwise 0.
- Invalid input returns **422**; `detail[].loc` names the offending field.
"""

# Input schema built from config; missing fields are allowed and filled by the pipeline.
# Unknown fields are rejected, so a typo like "sleep_hour" is not silently ignored.
Datapoint = create_model(
    "Datapoint",
    __config__=ConfigDict(extra="forbid"),
    id=(int | None, Field(None, description="Dataset row id. Accepted and ignored.")),
    **{c: (float | None, Field(None, ge=lo, le=hi, allow_inf_nan=False, strict=True, examples=[default],
                               description=f"From {lo} to {hi}. Missing: training median."))
       for c, (lo, hi, default) in NUMERIC_RANGES.items()},
    **{c: (Literal[tuple(levels)] | None, Field(None, examples=[levels[0]],
                                                description=f"One of {', '.join(levels)}. Missing: most frequent level."))
       for c, levels in CATEGORIES.items()},
)

Batch = Annotated[list[Datapoint], Field(min_length=1, max_length=MAX_BATCH)]


class Prediction(BaseModel):
    probability: float = Field(ge=0, le=1, description="Probability that the person is addicted.")
    addicted_label: Literal[0, 1] = Field(description=f"1 if probability ≥ {THRESHOLD}, otherwise 0.")


class Health(BaseModel):
    status: Literal["ok"]


state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()  # raises FileNotFoundError, so the server does not start without a model
    yield


app = FastAPI(title="Smartphone Addiction API", version="1.0.0", description=DESCRIPTION, lifespan=lifespan)


def _json_safe(value):
    # JSON has no NaN/Infinity, so echo them back as text instead of failing with a 500.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))})


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> Health:
    """The server is up and the model was loaded at startup."""
    return Health(status="ok")


@app.post("/predict")
def predict(point: Datapoint) -> Prediction:
    """Predict one datapoint."""
    return predict_batch([point])[0]


@app.post("/predict/batch", description=(
    f"Predict 1 to {MAX_BATCH} datapoints in one request. Predictions come back in the same order "
    "as the input. If any datapoint is invalid, the whole request fails with 422 and nothing is predicted."))
def predict_batch(points: Batch) -> list[Prediction]:
    probas = state["model"].predict_proba(to_frame([p.model_dump() for p in points]))[:, 1]
    return [Prediction(probability=float(p), addicted_label=int(p >= THRESHOLD)) for p in probas]
