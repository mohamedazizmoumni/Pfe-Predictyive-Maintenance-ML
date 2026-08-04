"""Pydantic models for the environmental risk analysis feature.

Deliberately independent of the C-MAPSS/RUL schemas in schemas_v2.py - this
feature scores real IoT temperature/humidity readings, never the 21-sensor
turbofan feature vector the RUL model was trained on.
"""

from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel


class EnvironmentRiskLevel(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class EnvironmentAnalysisRequest(BaseModel):
    temperature: float
    humidity: float


class EnvironmentAnalysisResponse(BaseModel):
    riskLevel: EnvironmentRiskLevel
    recommendations: List[str]
