"""Pydantic schemas for the equipment-photo vision module."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

from nlp.schemas import RiskLevel


class VisionAnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    description:      str = Field(..., description="Full free-text description from the vision model.")
    riskLevel:         RiskLevel
    keywords:          List[str]
    modelVersion:      str
    modelBackend:      str = Field(..., description='"moondream2" or "unavailable"')
    processingTimeMs:  float

    message: str = Field(
        default="",
        description="Chat-ready summary sentence for the frontend bubble.",
    )


class VisionHealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status:       str   # "UP" | "DEGRADED" — never crashes, degrades instead
    modelLoaded:  bool
    modelBackend: str
    modelVersion: str
    modelPath:    Optional[str] = None
