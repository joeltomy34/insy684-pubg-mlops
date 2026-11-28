"""Model API (FastAPI): /predict, /feedback, /health, /metrics."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from pubg.config import RAW_COLS
from pubg.db import feedback, get_engine, init_db, predictions

from .model_store import ModelStore
from .schemas import Feedback, PlayerMatch, Prediction, Reason

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")

# ----------------------------------------------------------------------------- Prometheus metrics
REQUESTS = Counter("pubg_api_requests_total", "HTTP requests", ["endpoint", "method", "status"])
LATENCY = Histogram(
    "pubg_api_request_latency_seconds",
    "Request latency",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
ERRORS = Counter("pubg_api_errors_total", "Errors by type", ["endpoint", "type"])
PREDICTIONS = Counter("pubg_predictions_total", "Predictions by verdict", ["verdict"])
SCORES = Histogram(
    "pubg_suspicion_score", "Suspicion scores served", buckets=(0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 25, 100)
)
MODEL_VERSION = Gauge("pubg_model_version", "Champion model version currently served")
MODEL_LOADED = Gauge("pubg_model_loaded", "1 if a model is loaded")

LABELS = {
    "killsNorm": "Kills (lobby-adjusted)",
    "damageNorm": "Damage (lobby-adjusted)",
    "headshotRate": "Headshot rate",
    "killStreakRate": "Kill-streak rate",
    "damagePerKill": "Damage per kill",
    "killsPerKm": "Kills per km walked",
    "itemsPerKm": "Weapons per km travelled",
    "walkSpeed": "Walking speed (m/s)",
    "killPlaceNorm": "Kill rank (relative)",
    "longestKill": "Longest kill (m)",
    "DBNOs": "Knock-downs",
    "assists": "Assists",
    "revives": "Revives",
    "heals": "Heals used",
    "boosts": "Boosts used",
    "weaponsAcquired": "Weapons picked up",
    "walkDistance": "Walk distance (m)",
    "rideDistance": "Ride distance (m)",
    "winPlacePerc": "Final placement",
    "isSolo": "Solo queue",
    "isDuo": "Duo queue",
    "isFPP": "First-person queue",
}

store = ModelStore(refresh_seconds=int(os.getenv("MODEL_REFRESH_SECONDS", "30")))
engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    if os.getenv("MONITORING_DB_URL"):
        try:
            engine = get_engine()
            init_db(engine)
        except Exception as e:  # monitoring is best-effort; predictions keep working
            log.warning("prediction logging disabled: %s", e)
            engine = None
    store.refresh()
    store.start_background_refresh()
    yield


app = FastAPI(title="PUBG Cheater Detection API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    endpoint = request.url.path
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        ERRORS.labels(endpoint, "internal").inc()
        REQUESTS.labels(endpoint, request.method, "500").inc()
        raise
    if endpoint != "/metrics":
        LATENCY.labels(endpoint).observe(time.perf_counter() - t0)
        REQUESTS.labels(endpoint, request.method, str(response.status_code)).inc()
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    ERRORS.labels(request.url.path, "validation").inc()
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "invalid input", "errors": errors})


def _log_prediction(row: dict) -> None:
    if engine is None:
        return
    try:
        with engine.begin() as conn:
            conn.execute(predictions.insert().values(**row))
    except Exception as e:
        log.warning("could not log prediction: %s", e)


@app.get("/health")
def health():
    MODEL_LOADED.set(1 if store.model is not None else 0)
    return {
        "status": "ok" if store.model is not None else "waiting_for_model",
        "model_loaded": store.model is not None,
        "model_version": store.version,
        "prediction_logging": engine is not None,
        "last_error": store.last_error,
    }


@app.post("/predict", response_model=Prediction)
def predict(player: PlayerMatch, background: BackgroundTasks):
    t0 = time.perf_counter()
    inputs = player.model_dump()
    df = pd.DataFrame([inputs])[RAW_COLS]
    num = [c for c in RAW_COLS if c != "matchType"]
    df[num] = df[num].astype(float)
    try:
        out, version = store.predict(df)
    except RuntimeError:
        ERRORS.labels("/predict", "model_unavailable").inc()
        raise HTTPException(503, "Model not loaded yet - the first training run may still be in progress") from None
    r = out.iloc[0]
    flagged = bool(r["is_flagged"])
    verdict = "Likely cheater - send for review" if flagged else "Looks like a normal player"
    reasons = [Reason(label=LABELS.get(x["feature"], x["feature"]), **x) for x in json.loads(r["reasons"])]
    latency = (time.perf_counter() - t0) * 1000
    request_id = str(uuid.uuid4())

    PREDICTIONS.labels("flagged" if flagged else "normal").inc()
    SCORES.observe(float(r["suspicion_score"]))
    if version and version.isdigit():
        MODEL_VERSION.set(int(version))
    background.add_task(
        _log_prediction,
        {
            "request_id": request_id,
            "model_version": version,
            "inputs": inputs,
            "suspicion_score": float(r["suspicion_score"]),
            "threshold": float(r["threshold"]),
            "is_flagged": int(flagged),
            "latency_ms": latency,
        },
    )
    return Prediction(
        request_id=request_id,
        model_version=version,
        suspicion_score=float(r["suspicion_score"]),
        threshold=float(r["threshold"]),
        is_flagged=flagged,
        verdict=verdict,
        percentile=float(r["percentile"]),
        reasons=reasons,
        latency_ms=round(latency, 2),
    )


@app.post("/feedback", status_code=202)
def post_feedback(fb: Feedback):
    """Ground truth for a past prediction (e.g. moderator decision). Used for performance metrics."""
    if engine is None:
        raise HTTPException(503, "prediction logging is disabled")
    try:
        with engine.begin() as conn:
            conn.execute(
                feedback.insert().values(
                    request_id=fb.request_id, is_cheater=int(fb.is_cheater), cheat_type=fb.cheat_type
                )
            )
    except Exception as e:
        ERRORS.labels("/feedback", "db").inc()
        raise HTTPException(409, f"could not store feedback: {e.__class__.__name__}") from None
    return {"status": "stored"}


@app.post("/model/reload")
def reload_model():
    changed = store.refresh()
    return {"reloaded": changed, "model_version": store.version}


@app.get("/metrics")
def metrics():
    MODEL_LOADED.set(1 if store.model is not None else 0)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
