"""Pydantic schemas for the maintenance NLP module."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FailureType(str, Enum):
    OVERHEATING     = "OVERHEATING"
    VIBRATION       = "VIBRATION"
    ELECTRICAL_FAILURE = "ELECTRICAL_FAILURE"
    HYDRAULIC_FAILURE  = "HYDRAULIC_FAILURE"
    SENSOR_FAILURE  = "SENSOR_FAILURE"
    UNKNOWN         = "UNKNOWN"


class RiskLevel(str, Enum):
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"


class QueryIntent(str, Enum):
    """What kind of input did the user send?"""
    DIAGNOSTIC   = "DIAGNOSTIC"    # Symptom / failure report → run classifier
    QUESTION     = "QUESTION"      # Direct question about machine state / sensors
    STATUS       = "STATUS"        # "give me a rapport / full status"
    COMMAND      = "COMMAND"       # "create a ticket / notify team"
    MACHINE_INFO = "MACHINE_INFO"  # "what does the machine do / what is it"
    UNKNOWN      = "UNKNOWN"       # Can't determine


class MachineContext(BaseModel):
    """Optional machine context sent by the frontend alongside the text."""
    model_config = ConfigDict(extra="ignore")

    machineId:   Optional[str] = None
    machineName: Optional[str] = None
    zone:        Optional[str] = None
    status:      Optional[str] = None        # "Active" / "Idle" / "Fault"
    healthScore: Optional[float] = None      # 0-100
    sensors:     Optional[Dict[str, Any]] = None   # {"temperature": 87, ...}
    activeAlerts: Optional[List[str]] = None
    lastMaintenance: Optional[str] = None
    role:        Optional[str] = None        # "OPERATOR" / "TECHNICIAN" / "ADMIN"


class NLPAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    machineId:          Optional[int] = None
    text:               str = Field(..., min_length=1)
    source:             str = Field(default="technician_report")
    machineContext:     Optional[MachineContext] = None
    conversationHistory: Optional[List[Dict[str, str]]] = None  # [{"role":"user","text":"..."}]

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
    saveModel:   bool = True


class NLPAnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    machineId:       Optional[int] = None
    failureType:     FailureType
    riskLevel:       RiskLevel
    keywords:        List[str]
    rootCause:       str
    recommendation:  str
    confidence:      float = Field(..., ge=0.0, le=1.0)
    cleanedText:     str
    modelVersion:    str
    processingTimeMs: float

    # ── Conversational additions ──────────────────────────────────────────
    message:         str = Field(
        default="",
        description="Human-readable chat reply. The frontend displays this as the AI assistant's text response.",
    )
    intent:          QueryIntent = Field(
        default=QueryIntent.DIAGNOSTIC,
        description="Detected intent of the user's input.",
    )
    isQuestion:      bool = Field(
        default=False,
        description="True when the input was a question rather than a symptom report.",
    )


class NLPTrainResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status:             str
    samples:            int
    trainAccuracy:      float = Field(..., ge=0.0, le=1.0)
    validationAccuracy: float = Field(..., ge=0.0, le=1.0)
    f1Score:            float = Field(..., ge=0.0, le=1.0)
    modelPath:          str
    trainedAt:          str
    classes:            List[str]


class NLPHealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status:        str
    modelLoaded:   bool
    modelVersion:  str
    featureCount:  int
    modelPath:     str
    lastTrainedAt: Optional[str] = None
