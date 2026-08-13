"""
FastAPI + Socket.IO entrypoint for the trajectory-aware C-MAPSS service.
"""

from __future__ import annotations

import logging
import time

import socketio
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

import config
from predictor_v2 import VERSION, sequence_predictor
from schemas_v2 import (
    BatchTelemetryRequest,
    BatchPredictionResponseV2,
    FeatureImportance,
    HealthResponseV2,
    ModelInfoResponseV2,
    PredictionResponseV2,
    TelemetryUpdate,
)
from api.nlp_routes import router as nlp_router
from api.vision_routes import router as vision_router
from api.face_routes import router as face_router
from api.inventory_routes import router as inventory_router
from api.environment_routes import router as environment_router
from inventory.service import inventory_shortage_service
from websocket.nlp_socket import register_nlp_socket_handlers


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


api = FastAPI(
    title="Trajectory-Aware Predictive Maintenance ML Service",
    version=VERSION,
    description="Dataset-driven C-MAPSS inference engine with Socket.IO ingestion",
)

api.include_router(nlp_router)
api.include_router(vision_router)
api.include_router(face_router)
api.include_router(inventory_router)
api.include_router(environment_router)

# Registers GET /metrics on `api` (before the Socket.IO ASGI wrapper below, so
# the wrapper's passthrough-for-unknown-paths behavior still reaches it).
# Attached to `api`, not `app` - see run.py, `app` is the socketio.ASGIApp
# wrapper. Same Prometheus text-format output the backend exposes at
# /actuator/prometheus - see sentinel-devops/docs/monitoring.md.
Instrumentator().instrument(api).expose(api)

api.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

socket_server = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins=config.ALLOWED_ORIGINS)
app = socketio.ASGIApp(socket_server, api)

register_nlp_socket_handlers(socket_server)

inventory_scheduler = BackgroundScheduler()


@api.on_event("startup")
async def start_inventory_scheduler():
    inventory_scheduler.add_job(
        inventory_shortage_service.run_check,
        "interval",
        minutes=config.INVENTORY_CHECK_INTERVAL_MINUTES,
        id="inventory_shortage_check",
    )
    inventory_scheduler.start()
    logger.info(
        "Inventory shortage scheduler started (interval=%d min)",
        config.INVENTORY_CHECK_INTERVAL_MINUTES,
    )


@api.on_event("shutdown")
async def stop_inventory_scheduler():
    inventory_scheduler.shutdown(wait=False)


# Paths that don't require the internal service key: infra health/liveness
# probes, API docs, and the Prometheus scrape endpoint (Prometheus can't send
# a custom auth header without a scrape-config version dependency - same
# public-by-default tradeoff already accepted for the backend's
# /actuator/health, see sentinel-devops/docs/monitoring.md for the follow-up
# on locking this down before real internet exposure). Everything else is
# server-to-server traffic from the Java backend, which already sends
# X-Internal-Key on every call (see MlRestTemplateConfig) - nothing here is
# meant to be reachable by a browser.
_PUBLIC_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json", "/metrics"}


@api.middleware("http")
async def require_internal_key(request: Request, call_next):
    if request.method != "OPTIONS" and request.url.path not in _PUBLIC_PATHS:
        provided_key = request.headers.get("X-Internal-Key")
        if provided_key != config.ML_INTERNAL_API_KEY:
            return JSONResponse(status_code=401, content={"detail": "Missing or invalid X-Internal-Key"})
    return await call_next(request)


@api.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    correlation_id = request.headers.get("X-Correlation-ID", "none")
    response = await call_next(request)
    latency_ms = round((time.time() - start) * 1000, 1)
    logger.info(
        "method=%s path=%s status=%s latency_ms=%s correlation_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        latency_ms,
        correlation_id,
    )
    return response


@socket_server.event
async def connect(sid, environ, auth):
    logger.info("socket connected sid=%s", sid)


@socket_server.event
async def disconnect(sid):
    logger.info("socket disconnected sid=%s", sid)


@socket_server.on("telemetry_update")
async def telemetry_update(sid, payload):
    prediction = sequence_predictor.ingest_and_predict(payload)
    result = prediction.model_dump()
    await socket_server.emit("prediction_update", result, room=sid)
    return result


@api.post("/telemetry", response_model=PredictionResponseV2)
async def ingest_telemetry(telemetry: TelemetryUpdate):
    if not sequence_predictor.is_ready:
        raise HTTPException(status_code=503, detail="Inference engine not ready")
    return sequence_predictor.ingest_and_predict(telemetry)


@api.post("/predict", response_model=BatchPredictionResponseV2)
async def predict_batch(request: BatchTelemetryRequest):
    predictions = sequence_predictor.predict_batch(request)
    return BatchPredictionResponseV2(predictions=predictions)


@api.get("/model-info", response_model=ModelInfoResponseV2)
async def model_info():
    return ModelInfoResponseV2(
        version=VERSION,
        modelType="Sequence-aware ensemble + trajectory anomaly engine",
        historyWindow=sequence_predictor.history_window,
        featureCount=len(sequence_predictor.feature_names) or 73,
        capabilities=[
            "Sequence-based anomaly detection",
            "Trajectory-aware RUL prediction",
            "Failure phase classification",
            "Socket.IO telemetry ingestion",
            "Face enrollment and recognition",
        ],
        metrics=sequence_predictor.metrics,
        topFeatures=[
            FeatureImportance(feature=name, importance=round(importance, 4))
            for name, importance in sequence_predictor.get_top_features(10)
        ],
    )


@api.get("/health", response_model=HealthResponseV2)
async def health():
    return HealthResponseV2(
        status="UP",
        modelLoaded=sequence_predictor.model_loaded,
        socketIOReady=True,
        version=VERSION,
        uptime=round(sequence_predictor.uptime_seconds, 1),
    )


@api.get("/capabilities")
async def capabilities():
    return {
        "version": VERSION,
        "telemetry": "raw C-MAPSS cycle replay only",
        "streaming": "Socket.IO telemetry_update event",
        "engine": {
            "anomaly": "trajectory deviation + acceleration + regime shift",
            "rul": "sequence-aware primary estimate with ensemble fallback",
            "phase": "HEALTHY / DEGRADING / PRE_FAILURE / FAILURE",
            "fusion": "risk fusion across anomaly, RUL, and phase",
        },
    }


@api.get("/")
async def root():
    return {
        "service": "Trajectory-Aware Predictive Maintenance ML Service",
        "version": VERSION,
        "status": "UP",
        "description": "C-MAPSS replay-driven industrial inference engine",
        "endpoints": ["POST /telemetry", "POST /predict", "GET /model-info", "GET /health",
                      "POST /nlp/analyze", "GET /nlp/health",
                      "POST /vision/analyze-equipment", "GET /vision/health",
                      "POST /face/enroll", "POST /face/recognize", "GET /face/stats",
                      "POST /inventory/check", "GET /inventory/status",
                      "POST /environment/analyze"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
