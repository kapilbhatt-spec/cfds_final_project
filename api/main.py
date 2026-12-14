# Prediction API: uv run uvicorn api.main:app --reload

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

# Input schema built from config; missing fields are allowed and filled by the pipeline.
# Unknown fields are rejected, so a typo like "sleep_hour" is not silently ignored.
Datapoint = create_model(
    "Datapoint",
    __config__=ConfigDict(extra="forbid"),
    id=(int | None, None),  # dataset row id: accepted and ignored
    **{c: (float | None, Field(None, ge=lo, le=hi, allow_inf_nan=False)) for c, (lo, hi, _) in NUMERIC_RANGES.items()},
    **{c: (Literal[tuple(levels)] | None, None) for c, levels in CATEGORIES.items()},
)


class Prediction(BaseModel):
    probability: float
    addicted_label: int


state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()
    yield


app = FastAPI(title="Smartphone Addiction API", lifespan=lifespan)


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
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(point: Datapoint) -> Prediction:
    return predict_batch([point])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(points: Annotated[list[Datapoint], Field(min_length=1, max_length=1000)]) -> list[Prediction]:
    probas = state["model"].predict_proba(to_frame([p.model_dump() for p in points]))[:, 1]
    return [Prediction(probability=float(p), addicted_label=int(p >= THRESHOLD)) for p in probas]
