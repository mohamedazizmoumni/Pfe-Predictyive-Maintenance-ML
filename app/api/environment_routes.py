"""FastAPI routes for environmental risk analysis (real IoT temperature/humidity)."""

from __future__ import annotations

from fastapi import APIRouter

from environment.schemas import EnvironmentAnalysisRequest, EnvironmentAnalysisResponse
from environment.service import environment_analyzer

router = APIRouter(prefix="/environment", tags=["environment"])


@router.post("/analyze", response_model=EnvironmentAnalysisResponse)
async def analyze_environment(request: EnvironmentAnalysisRequest) -> EnvironmentAnalysisResponse:
    """
    Score a real temperature/humidity reading. Independent of the RUL model -
    input is never combined with the 21-sensor C-MAPSS feature vector.
    """
    return environment_analyzer.analyze(request.temperature, request.humidity)
