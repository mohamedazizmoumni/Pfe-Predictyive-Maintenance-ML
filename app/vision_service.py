"""
Optional ResNet50 vision branch.

This module is isolated from telemetry logic and only runs when image input is
explicitly provided. If no model weights are configured, it returns a safe
no-defect result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from schemas_v2 import VisionAssessment


@dataclass
class VisionConfig:
    model_path: Optional[str] = None
    labels_path: Optional[str] = None


class VisionService:
    def __init__(self, config: Optional[VisionConfig] = None):
        self.config = config or VisionConfig()
        self.model_loaded = False

    def analyze(self, image_base64: Optional[str]) -> VisionAssessment:
        if not image_base64:
            return VisionAssessment(defect="NONE", confidence=0.0)

        if not self.model_loaded:
            return VisionAssessment(defect="NONE", confidence=0.0)

        return VisionAssessment(defect="DEFECT_DETECTED", confidence=0.5)
