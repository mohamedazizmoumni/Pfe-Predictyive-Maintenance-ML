"""High-level orchestration for equipment-photo analysis."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from nlp.keyword_extractor import KeywordExtractor
from nlp.risk_detector import RiskDetector
from nlp.schemas import RiskLevel
from vision.image_utils import VisionImageUtils
from vision.schemas import VisionAnalyzeResponse, VisionHealthResponse
from vision.vlm_model import MODEL_ID, MODEL_REVISION, MoondreamVLM

logger = logging.getLogger(__name__)
VISION_VERSION = "1.0.0"

MAINTENANCE_PROMPT = (
    "You are inspecting a piece of industrial equipment. Describe in detail what "
    "you see: the type of equipment, its visible condition, and specifically call "
    "out any damage, wear, rust or corrosion, fluid leaks, cracks, loose or missing "
    "parts, abnormal gauge/dial readings, or warning indicators. If nothing abnormal "
    "is visible, say so explicitly rather than omitting a conclusion."
)


class VisionService:
    def __init__(self) -> None:
        self.vlm = MoondreamVLM()
        # Reuse the existing NLP building blocks for structured fields rather
        # than inventing new keyword/risk heuristics for photo descriptions.
        self.keyword_extractor = KeywordExtractor()
        self.risk_detector = RiskDetector()

    @property
    def model_loaded(self) -> bool:
        return self.vlm.is_loaded

    def analyze(self, image_bytes: bytes, question: Optional[str] = None) -> VisionAnalyzeResponse:
        started_at = datetime.now(timezone.utc)

        image = VisionImageUtils.load_pil_image_from_bytes(image_bytes)
        if image is None:
            raise ValueError("Invalid image format")

        if not self.model_loaded:
            # Never 500 just because the model isn't installed/downloaded —
            # degrade to an explicit, honest message (same philosophy as
            # FailureClassifierModel's _fallback_predict in app/nlp/classifier.py).
            return VisionAnalyzeResponse(
                description="Automated visual analysis is currently unavailable.",
                riskLevel=RiskLevel.LOW,
                keywords=[],
                modelVersion=VISION_VERSION,
                modelBackend="unavailable",
                processingTimeMs=0.0,
                message="I couldn't run visual analysis on this photo right now, but it has been saved to the record.",
            )

        description = self.vlm.describe(image, question or MAINTENANCE_PROMPT)

        keywords_result = self.keyword_extractor.extract(
            text=description,
            cleaned_text=description,
            classifier=None,
        )
        risk = self.risk_detector.assess(description, "UNKNOWN", keywords_result.keywords)

        processing_ms = round((datetime.now(timezone.utc) - started_at).total_seconds() * 1000.0, 2)

        return VisionAnalyzeResponse(
            description=description,
            riskLevel=risk.level,
            keywords=keywords_result.keywords,
            modelVersion=VISION_VERSION,
            modelBackend="moondream2",
            processingTimeMs=processing_ms,
            message=description[:280],
        )

    async def analyze_async(self, image_bytes: bytes, question: Optional[str] = None) -> VisionAnalyzeResponse:
        return await asyncio.to_thread(self.analyze, image_bytes, question)

    def health(self) -> VisionHealthResponse:
        return VisionHealthResponse(
            status="UP" if self.model_loaded else "DEGRADED",
            modelLoaded=self.model_loaded,
            modelBackend="moondream2" if self.model_loaded else "unavailable",
            modelVersion=VISION_VERSION,
            modelPath=f"{MODEL_ID}@{MODEL_REVISION}",
        )


vision_service = VisionService()
