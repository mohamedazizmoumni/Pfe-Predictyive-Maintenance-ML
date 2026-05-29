"""
Schemas for the raw C-MAPSS trajectory-driven ML service.

The Python service now consumes ordered telemetry only. The backend is the
single source of truth and replays C-MAPSS cycles progressively.
"""

from enum import Enum
from typing import List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AnomalyType(str, Enum):
    NONE = "NONE"
    TRAJECTORY_DEVIATION = "TRAJECTORY_DEVIATION"
    ACCELERATED_DEGRADATION = "ACCELERATED_DEGRADATION"
    REGIME_CHANGE = "REGIME_CHANGE"


class FailurePhase(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADING = "DEGRADING"
    PRE_FAILURE = "PRE_FAILURE"
    FAILURE = "FAILURE"


class TelemetryUpdate(BaseModel):
    """
    Raw C-MAPSS replay event.

    `sensors` should contain the ordered C-MAPSS row values after unit_id and
    cycle. The expected payload is the 24-value vector:
    [setting1, setting2, setting3, sensor1..sensor21].
    """

    model_config = ConfigDict(extra="ignore")

    machineId: Union[int, str]
    cycle: int = Field(..., ge=0)
    sensors: List[float] = Field(..., min_length=21)
    imageBase64: Optional[str] = None

    @field_validator("sensors")
    @classmethod
    def validate_sensor_vector(cls, value: List[float]) -> List[float]:
        if len(value) < 21:
            raise ValueError("sensors must contain at least 21 ordered values")
        return value


class BatchTelemetryRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    telemetry: List[TelemetryUpdate]


class VisionAssessment(BaseModel):
    defect: str = "NONE"
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class PredictionResponseV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    machineId: Union[int, str]
    cycle: int
    rul: float = Field(..., ge=0.0)
    anomalyScore: float = Field(..., ge=0.0, le=1.0)
    anomalyType: AnomalyType
    failurePhase: FailurePhase
    riskLevel: RiskLevel
    vision: VisionAssessment = Field(default_factory=VisionAssessment)
    explanation: str


class BatchPredictionResponseV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    predictions: List[PredictionResponseV2]


class ModelInfoResponseV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: str
    modelType: str
    historyWindow: int
    featureCount: int
    capabilities: List[str]
    metrics: dict


class HealthResponseV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str
    modelLoaded: bool
    socketIOReady: bool
    version: str
    uptime: Optional[float] = None
