"""FastAPI app: a JSON API for the two frequency models and the static web page.

Run locally:  uvicorn app.main:app --reload
Then open http://localhost:8000 (site) or http://localhost:8000/docs (API).
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from app.schemas import MetaOut, PolicyIn, PredictionOut
from insurance_pricing import config
from insurance_pricing.predict import FrequencyPredictor

STATIC_DIR = Path(__file__).parent / "static"
# Settings come from the environment (12-factor), with a default for local runs.
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", config.ARTIFACTS_DIR))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models once, when the server starts, not on every request.
    app.state.predictor = FrequencyPredictor.load(ARTIFACTS_DIR)
    yield


app = FastAPI(
    title="Claim frequency: GLM vs XGBoost",
    description=(
        "Expected number of motor insurance claims in one policy year, from a Poisson GLM "
        "and from XGBoost (Poisson objective). Demo project: the models use a small subset "
        "of the data, see the note on the main page."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_predictor(request: Request) -> FrequencyPredictor:
    return request.app.state.predictor


@app.get("/health")
def health(request: Request) -> dict:
    meta = get_predictor(request).metadata
    return {"status": "ok", "model_created_at": meta["created_at"], "git_commit": meta["git_commit"]}


@app.get("/api/meta", response_model=MetaOut)
def meta(request: Request) -> dict:
    """Data size, test metrics and input ranges. The web page builds its form from this."""
    return get_predictor(request).metadata


@app.post("/api/predict", response_model=PredictionOut)
def predict(policy: PolicyIn, request: Request) -> dict:
    """Expected claims in one year for one policy, with the factors of each model."""
    return get_predictor(request).predict(policy.model_dump())


# Mounted last: the API routes above have priority over the static files.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
