"""
FastAPI ML Service — compatible with Spring Boot backend contract.
Endpoints: POST /predict, GET /model-info, GET /health
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import logging
import time

from schemas import (
    PredictionRequest, PredictionResponse,
    ModelInfoResponse, HealthResponse
)
from predictor import predictor, VERSION
from api.nlp_routes import router as nlp_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Predictive Maintenance ML Service",
    version=VERSION,
    description="XGBoost + Random Forest ensemble for turbofan RUL prediction"
)

app.include_router(nlp_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    correlation_id = request.headers.get("X-Correlation-ID", "none")
    response = await call_next(request)
    latency_ms = round((time.time() - start) * 1000, 1)
    logger.info(
        f"method={request.method} path={request.url.path} "
        f"status={response.status_code} latency_ms={latency_ms} "
        f"correlation_id={correlation_id}"
    )
    return response


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest,
                  http_request: Request):
    """
    Predict RUL from normalized 24-feature input.
    
    Input:  {"features": [[f1, f2, ..., f24]]}
    Output: {"prediction": [168.5]}
    
    - Returns 422 if feature count is wrong (Java won't retry)
    - Returns 500 on model errors (Java will retry 3x)
    """
    if not predictor.model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Extract machine_id from header if provided (for rolling history)
    machine_id = int(http_request.headers.get("X-Machine-ID", "0"))

    expected = predictor.feature_count
    for i, row in enumerate(request.features):
        if len(row) != 24:  # We always receive 24 from Java normalization
            raise HTTPException(
                status_code=422,
                detail=f"Row {i}: expected 24 features, got {len(row)}"
            )

    try:
        predictions = predictor.predict(request.features, machine_id)
        logger.info(f"machine_id={machine_id} rul={predictions[0]}")
        return PredictionResponse(prediction=predictions)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info", response_model=ModelInfoResponse)
async def model_info():
    """Returns model metadata. Java backend calls this to verify connectivity."""
    return ModelInfoResponse(
        feature_count=24,   # What Java sends us (before expansion)
        feature_names=[
            "setting1", "setting2", "setting3",
            *[f"sensor{i}" for i in range(1, 22)]
        ],
        version=VERSION,
        model_loaded=predictor.model_loaded,
        metrics=predictor.metrics
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check. Java actuator checks this endpoint."""
    status = "UP" if predictor.model_loaded else "DOWN"
    return HealthResponse(
        status=status,
        model_loaded=predictor.model_loaded,
        version=VERSION
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)