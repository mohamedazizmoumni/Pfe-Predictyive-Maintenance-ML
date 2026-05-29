from pydantic import BaseModel, field_validator
from typing import List, Dict, Optional
import math


class PredictionRequest(BaseModel):
    """Matches Java PredictionRequest DTO exactly."""
    features: List[List[float]]

    @field_validator('features')
    @classmethod
    def validate_features(cls, v):
        if not v:
            raise ValueError("features cannot be empty")
        for row in v:
            if any(math.isnan(x) or math.isinf(x) for x in row):
                raise ValueError("features contain NaN or Infinity")
        return v


class PredictionResponse(BaseModel):
    """Matches Java PredictionResponse DTO exactly."""
    prediction: List[float]


class ModelInfoResponse(BaseModel):
    feature_count: int
    feature_names: List[str]
    version: str
    model_loaded: bool
    metrics: Dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str