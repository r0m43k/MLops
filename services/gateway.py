"""API in front of ClearML Serving: /predict, /evaluate and Prometheus metrics."""

import hashlib
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=10000)

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("text must contain non-whitespace characters")
        return value


class EvaluationRequest(PredictRequest):
    label: Literal[0, 1]
    sample_id: Optional[str] = Field(default=None, min_length=1, max_length=200)
    label_source: str = Field(min_length=1, max_length=300)


class ServingPrediction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prediction: Literal[0, 1]
    probability_positive: float = Field(ge=0, le=1)
    model_version: str = Field(min_length=1, max_length=100)
    model_id: str = Field(min_length=1, max_length=100)


class DemoAlertRequest(BaseModel):
    enabled: bool = True
    duration_seconds: int = Field(default=60, ge=5, le=300)


class ForwardedPrefix:
    """Honour X-Forwarded-Prefix from the reverse proxy (Caddy serves this API under /api).

    Only root_path changes, so /docs loads <prefix>/openapi.json; routing and direct
    loopback requests without the header are unaffected.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            prefix = dict(scope.get("headers") or []).get(b"x-forwarded-prefix", b"").decode("latin-1").rstrip("/")
            if prefix.startswith("/") and len(prefix) <= 64 and " " not in prefix:
                scope = dict(scope, root_path=prefix)
        await self.app(scope, receive, send)


def create_app(serving_url=None, db_path=None, transport=None, demo_mode=None):
    """Factory allows HTTP transport injection in tests; never supplies a predictor."""
    app = FastAPI(title="Amazon sentiment gateway", version="1.0.0")
    app.add_middleware(ForwardedPrefix)
    upstream = serving_url or os.environ.get("SERVING_URL", "http://serving:8080/serve/sentiment")
    database = Path(db_path or os.environ.get("QUALITY_DB", "data/quality.sqlite3"))
    enabled_demo = os.environ.get("DEMO_MODE", "false").lower() == "true" if demo_mode is None else demo_mode
    registry = CollectorRegistry()
    requests = Counter("sentiment_requests", "Completed inference attempts", ["route", "outcome"], registry=registry)
    latency = Histogram("sentiment_request_duration_seconds", "Gateway to serving round trip", ["route"], buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2, 5, 10, 30), registry=registry)
    labeled = Counter("sentiment_labeled", "Unique evaluations with a supplied ground truth", ["model_version", "model_id", "correct"], registry=registry)
    confusion = Counter("sentiment_confusion", "Unique labeled outcomes", ["model_version", "model_id", "truth", "prediction"], registry=registry)
    demo = Gauge("sentiment_demo_threshold_breach", "Explicit demo threshold breach; no model quality is fabricated", registry=registry)
    demo.set(0)
    for route in ("/predict", "/evaluate", "/ready"):
        for outcome in ("success", "error"):
            requests.labels(route, outcome).inc(0)
        latency.labels(route)
    lock = threading.Lock()
    app.state.demo_timer = None
    app.state.registry = registry

    @contextmanager
    def connection():
        database.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(database), timeout=10)
        try:
            db.execute("""CREATE TABLE IF NOT EXISTS evaluations (
                model_id TEXT NOT NULL, sample_id TEXT NOT NULL, observed_at TEXT NOT NULL,
                model_version TEXT NOT NULL, text_sha256 TEXT NOT NULL,
                truth INTEGER NOT NULL, prediction INTEGER NOT NULL,
                probability_positive REAL NOT NULL, label_source TEXT NOT NULL,
                PRIMARY KEY (model_id, sample_id))""")
            with db:
                yield db
        finally:
            db.close()

    async def infer(text, route):
        start = time.perf_counter()
        outcome = "error"
        try:
            async with httpx.AsyncClient(timeout=30, transport=transport) as client:
                response = await client.post(upstream, json={"text": text})
                response.raise_for_status()
            result = ServingPrediction.model_validate(response.json()).model_dump()
            outcome = "success"
            result.update(endpoint=upstream, request_id=str(uuid.uuid4()))
            return result
        except (httpx.HTTPError, ValidationError, ValueError) as error:
            # Exception bodies may contain server internals; keep public errors concise.
            raise HTTPException(status_code=502, detail="ClearML Serving unavailable or returned an invalid prediction") from error
        finally:
            requests.labels(route, outcome).inc()
            latency.labels(route).observe(time.perf_counter() - start)

    @app.get("/health")
    def health():
        return {"status": "alive", "prediction_backend": "ClearML Serving", "quality_window": "Prometheus increase over 5m"}

    @app.get("/ready")
    async def ready():
        result = await infer("This product works well.", "/ready")
        return {"status": "ready", "model_version": result["model_version"], "model_id": result["model_id"]}

    @app.post("/predict")
    async def predict(request: PredictRequest):
        return await infer(request.text, "/predict")

    @app.post("/evaluate")
    async def evaluate(request: EvaluationRequest):
        result = await infer(request.text, "/evaluate")
        text_hash = hashlib.sha256(request.text.encode("utf-8")).hexdigest()
        sample_id = request.sample_id or text_hash
        now = datetime.now(timezone.utc).isoformat()
        with connection() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT text_sha256, truth FROM evaluations WHERE model_id=? AND sample_id=?", (result["model_id"], sample_id)).fetchone()
            if previous is not None and previous != (text_hash, request.label):
                raise HTTPException(status_code=409, detail="sample_id already has a different text or ground truth for this model")
            cursor = db.execute("INSERT OR IGNORE INTO evaluations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (result["model_id"], sample_id, now, result["model_version"], text_hash, request.label, result["prediction"], result["probability_positive"], request.label_source))
            counted = cursor.rowcount == 1
        correct = result["prediction"] == request.label
        # A deduplicated warmup after restart must also expose the zero baseline.
        # Only newly inserted observations increment these process-local counters.
        for value in ("true", "false"):
            labeled.labels(result["model_version"], result["model_id"], value).inc(0)
        for truth in ("0", "1"):
            for predicted in ("0", "1"):
                confusion.labels(result["model_version"], result["model_id"], truth, predicted).inc(0)
        if counted:
            labeled.labels(result["model_version"], result["model_id"], str(correct).lower()).inc()
            confusion.labels(result["model_version"], result["model_id"], str(request.label), str(result["prediction"])).inc()
        result.update(label=request.label, correct=correct, quality_counted=counted, sample_id=sample_id, label_source=request.label_source, observed_at=now)
        return result

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/demo/alert")
    def demo_alert(request: DemoAlertRequest):
        if not enabled_demo:
            raise HTTPException(status_code=403, detail="Start the local gateway with DEMO_MODE=true to enable this demonstration")
        with lock:
            if app.state.demo_timer:
                app.state.demo_timer.cancel()
            demo.set(int(request.enabled))
            expiry = None
            if request.enabled:
                expiry = (datetime.now(timezone.utc) + timedelta(seconds=request.duration_seconds)).isoformat()
                timer = threading.Timer(request.duration_seconds, lambda: demo.set(0))
                timer.daemon = True
                timer.start()
                app.state.demo_timer = timer
        return {"demo_threshold_breach": request.enabled, "automatically_restores_at": expiry}

    return app


app = create_app()
