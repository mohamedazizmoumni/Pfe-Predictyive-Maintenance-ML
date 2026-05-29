"""Pydantic schemas for the maintenance NLP module."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FailureType(str, Enum):
    OVERHEATING = "OVERHEATING"
    VIBRATION = "VIBRATION"
    ELECTRICAL_FAILURE = "ELECTRICAL_FAILURE"
    HYDRAULIC_FAILURE = "HYDRAULIC_FAILURE"
    SENSOR_FAILURE = "SENSOR_FAILURE"
    UNKNOWN = "UNKNOWN"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class NLPAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    machineId: Optional[int] = None
    text: str = Field(..., min_length=1)
    source: str = Field(default="technician_report")

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text cannot be empty")
        return cleaned


class NLPTrainRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    datasetPath: Optional[str] = None
    saveModel: bool = True


class NLPAnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    machineId: Optional[int] = None
    failureType: FailureType
    riskLevel: RiskLevel
    keywords: List[str]
    rootCause: str
    recommendation: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    cleanedText: str
    modelVersion: str
    processingTimeMs: float


class NLPTrainResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str
    samples: int
    trainAccuracy: float = Field(..., ge=0.0, le=1.0)
    validationAccuracy: float = Field(..., ge=0.0, le=1.0)
    f1Score: float = Field(..., ge=0.0, le=1.0)
    modelPath: str
    trainedAt: str
    classes: List[str]


class NLPHealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str
    modelLoaded: bool
    modelVersion: str
    featureCount: int
    modelPath: str
    lastTrainedAt: Optional[str] = None
