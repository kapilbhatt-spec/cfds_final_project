"""FastAPI service that serves the trained model.

    uv run uvicorn api.main:app --reload
"""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, create_model

from smart_phone_addiction_app.config import CATEGORIES, NUMERIC_RANGES
from smart_phone_addiction_app.data import to_frame
from smart_phone_addiction_app.metrics import THRESHOLD
from smart_phone_addiction_app.pipeline import load_model

# Request schema generated from config: every field is optional (missing values
# are imputed by the pipeline), numbers must be within the configured range and
# categoricals must be one of the known levels. Extra keys such as "id" are ignored.
Datapoint = create_model(
    "Datapoint",
    **{c: (float | None, Field(None, ge=lo, le=hi)) for c, (lo, hi, _) in NUMERIC_RANGES.items()},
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
