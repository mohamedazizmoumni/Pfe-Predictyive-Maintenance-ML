"""
FastAPI + Socket.IO entrypoint for the trajectory-aware C-MAPSS service.
"""

from __future__ import annotations

import logging
import time

import socketio
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from predictor_v2 import VERSION, sequence_predictor
from schemas_v2 import (
    BatchTelemetryRequest,
    BatchPredictionResponseV2,
    HealthResponseV2,
    ModelInfoResponseV2,
    PredictionResponseV2,
    TelemetryUpdate,
)
from api.nlp_routes import router as nlp_router
from websocket.nlp_socket import register_nlp_socket_handlers


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


api = FastAPI(
    title="Trajectory-Aware Predictive Maintenance ML Service",
    version=VERSION,
    description="Dataset-driven C-MAPSS inference engine with Socket.IO ingestion",
)

api.include_router(nlp_router)

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

socket_server = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
app = socketio.ASGIApp(socket_server, api)

register_nlp_socket_handlers(socket_server)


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
            "Optional vision fusion",
            "Socket.IO telemetry ingestion",
        ],
        metrics=sequence_predictor.metrics,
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
            "fusion": "risk fusion across anomaly, RUL, phase, and vision",
        },
    }


@api.get("/")
async def root():
    return {
        "service": "Trajectory-Aware Predictive Maintenance ML Service",
        "version": VERSION,
        "status": "UP",
        "description": "C-MAPSS replay-driven industrial inference engine",
        "endpoints": ["POST /telemetry", "POST /predict", "GET /model-info", "GET /health"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
