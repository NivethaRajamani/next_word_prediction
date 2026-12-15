"""FastAPI service.

    uvicorn api.main:app --reload            # then open http://127.0.0.1:8000
    NWP_ARTIFACT_DIR=/path/to/artifacts uvicorn api.main:app
"""
from __future__ import annotations

import os
import random
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from nwp.predictor import NextWordPredictor
from nwp.registry import ModelRegistry

from .schemas import CompareResponse, HealthResponse, ModelSummary, PredictRequest, PredictResponse

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.lock = threading.Lock()
    app.state.registry = None
    app.state.load_error = None
    try:
        app.state.registry = ModelRegistry.from_artifacts(os.getenv("NWP_ARTIFACT_DIR", "artifacts"))
    except Exception as exc:  # keep the server up so /health can explain what is wrong
        app.state.load_error = str(exc)
    yield


app = FastAPI(
    title="Next Word Prediction API",
    version="1.1.0",
    description="Recurrent (SimpleRNN / LSTM / GRU) language models that predict and generate the next words.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _registry(request: Request) -> ModelRegistry:
    reg = request.app.state.registry
    if reg is None:
        raise HTTPException(503, detail=f"Model not loaded: {request.app.state.load_error}")
    return reg


def _resolve(request: Request, name: str | None) -> tuple[str, NextWordPredictor]:
    reg = _registry(request)
    try:
        return reg.get(name)
    except KeyError:
        raise HTTPException(404, detail=f"Unknown model '{name}'. Available: {', '.join(reg.names)}")


def _run(name: str, pred: NextWordPredictor, body: PredictRequest, seed: int | None) -> PredictResponse:
    r = pred.predict_next(body.text, top_k=body.top_k)
    generated = None
    if body.num_words > 0:
        words = pred.generate(
            body.text, body.num_words, temperature=body.temperature, top_k=body.sample_top_k,
            top_p=body.top_p, repetition_penalty=body.repetition_penalty, seed=seed,
        )
        generated = " ".join(words)
    return PredictResponse(
        model=name, input_text=body.text, tokens=r.tokens, oov_tokens=r.oov_tokens,
        predicted_word=r.next_word, probability=r.probability, predictions=r.predictions,
        generated_text=generated,
        full_text=f"{body.text} {generated}" if generated else None,
        warnings=r.warnings,
    )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    loaded = request.app.state.registry is not None
    return HealthResponse(status="ok" if loaded else "degraded", model_loaded=loaded,
                          detail=request.app.state.load_error)


@app.get("/models", response_model=list[ModelSummary])
def list_models(request: Request):
    """Models available for selection, with their held-out test metrics when known."""
    return _registry(request).listing()


@app.get("/model-info")
def model_info(request: Request, model: str | None = None):
    _, pred = _resolve(request, model)
    return pred.info()


# Plain `def` (not async): FastAPI runs these in a worker thread so inference
# never blocks the event loop.
@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    name, pred = _resolve(request, body.model)
    with request.app.state.lock:
        return _run(name, pred, body, body.seed)


@app.post("/compare", response_model=CompareResponse)
def compare(body: PredictRequest, request: Request):
    """Run the same input through every available model (same sampling seed for all)."""
    reg = _registry(request)
    seed = body.seed if body.seed is not None else random.randint(0, 2**31 - 1)
    with request.app.state.lock:
        results = [_run(n, reg.predictors[n], body, seed) for n in reg.names]
    return CompareResponse(input_text=body.text, seed=seed if body.num_words > 0 else None, results=results)
