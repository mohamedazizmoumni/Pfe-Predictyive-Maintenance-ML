"""High-level NLP orchestration service."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from nlp.classifier import FailureClassifierModel
from nlp.keyword_extractor import KeywordExtractor
from nlp.preprocessing import TextPreprocessor
from nlp.recommendation_engine import RecommendationEngine
from nlp.risk_detector import RiskDetector
from nlp.root_cause import RootCauseDetector
from nlp.schemas import (
    FailureType,
    NLPAnalyzeRequest,
    NLPAnalyzeResponse,
    NLPHealthResponse,
    NLPTrainRequest,
    NLPTrainResponse,
    RiskLevel,
)


logger = logging.getLogger(__name__)
NLP_VERSION = "1.0.0"


def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class NLPService:
    def __init__(self) -> None:
        self.project_root = Path(__file__).resolve().parents[2]
        self.model_dir = self.project_root / "models" / "nlp"
        self.dataset_path = self.project_root / "data" / "nlp_training_examples.csv"

        self.preprocessor = TextPreprocessor()
        self.classifier = FailureClassifierModel(self.model_dir, self.preprocessor)
        self.keyword_extractor = KeywordExtractor()
        self.risk_detector = RiskDetector()
        self.root_cause_detector = RootCauseDetector()
        self.recommendation_engine = RecommendationEngine()

    @property
    def model_loaded(self) -> bool:
        return self.classifier.is_loaded

    @property
    def feature_count(self) -> int:
        if not self.classifier.pipeline:
            return 0
        vectorizer = self.classifier.pipeline.named_steps["tfidf"]
        return len(vectorizer.get_feature_names_out())

    @property
    def last_trained_at(self) -> Optional[str]:
        trained_at = self.classifier.metadata.get("trained_at")
        return str(trained_at) if trained_at else None

    def analyze(self, payload: NLPAnalyzeRequest | Dict) -> NLPAnalyzeResponse:
        if not isinstance(payload, NLPAnalyzeRequest):
            payload = NLPAnalyzeRequest.model_validate(payload)

        started_at = datetime.now(timezone.utc)
        processed = self.preprocessor.process(payload.text)

        prediction = self.classifier.predict(payload.text)
        failure_type = self._map_failure_type(prediction.label, payload.text)

        keywords_result = self.keyword_extractor.extract(
            text=payload.text,
            cleaned_text=processed.cleaned_text,
            classifier=self.classifier,
        )
        risk = self.risk_detector.assess(payload.text, failure_type.value, keywords_result.keywords)
        root_cause = self.root_cause_detector.detect(payload.text, failure_type.value, keywords_result.keywords)
        recommendation = self.recommendation_engine.generate(
            failure_type=failure_type.value,
            risk_level=risk.level,
            root_cause=root_cause.root_cause,
            keywords=keywords_result.keywords,
        )

        confidence = _clamp_01(
            0.45 * prediction.confidence
            + 0.20 * risk.score
            + 0.20 * root_cause.confidence
            + 0.15 * keywords_result.relevance
        )

        return NLPAnalyzeResponse(
            machineId=payload.machineId,
            failureType=failure_type,
            riskLevel=risk.level,
            keywords=keywords_result.keywords,
            rootCause=root_cause.root_cause,
            recommendation=recommendation,
            confidence=round(confidence, 2),
            cleanedText=processed.cleaned_text,
            modelVersion=NLP_VERSION,
            processingTimeMs=round((datetime.now(timezone.utc) - started_at).total_seconds() * 1000.0, 2),
        )

    async def analyze_async(self, payload: NLPAnalyzeRequest | Dict) -> NLPAnalyzeResponse:
        return await asyncio.to_thread(self.analyze, payload)

    def train(self, payload: NLPTrainRequest | Dict | None = None) -> NLPTrainResponse:
        if payload is None:
            payload = NLPTrainRequest()
        elif not isinstance(payload, NLPTrainRequest):
            payload = NLPTrainRequest.model_validate(payload)

        dataset_path = Path(payload.datasetPath) if payload.datasetPath else self.dataset_path
        if not dataset_path.exists():
            raise FileNotFoundError(f"Training dataset not found: {dataset_path}")

        dataset = pd.read_csv(dataset_path)
        if "text" not in dataset.columns or "label" not in dataset.columns:
            raise ValueError("dataset must contain 'text' and 'label' columns")

        metrics = self.classifier.train(dataset["text"].tolist(), dataset["label"].tolist())

        metadata = self.classifier.metadata
        return NLPTrainResponse(
            status="trained",
            samples=int(metadata.get("samples", len(dataset))),
            trainAccuracy=round(float(metrics["train_accuracy"]), 3),
            validationAccuracy=round(float(metrics["validation_accuracy"]), 3),
            f1Score=round(float(metrics["f1_score"]), 3),
            modelPath=str(self.classifier.model_path),
            trainedAt=str(metadata.get("trained_at", datetime.now(timezone.utc).isoformat())),
            classes=[str(item) for item in metadata.get("classes", [])],
        )

    async def train_async(self, payload: NLPTrainRequest | Dict | None = None) -> NLPTrainResponse:
        return await asyncio.to_thread(self.train, payload)

    def health(self) -> NLPHealthResponse:
        return NLPHealthResponse(
            status="UP" if self.model_loaded else "READY",
            modelLoaded=self.model_loaded,
            modelVersion=NLP_VERSION,
            featureCount=self.feature_count,
            modelPath=str(self.classifier.model_path),
            lastTrainedAt=self.last_trained_at,
        )

    @staticmethod
    def _map_failure_type(label: str, text: str) -> FailureType:
        normalized = text.lower()
        direct = {
            "OVERHEATING": FailureType.OVERHEATING,
            "VIBRATION": FailureType.VIBRATION,
            "ELECTRICAL_FAILURE": FailureType.ELECTRICAL_FAILURE,
            "HYDRAULIC_FAILURE": FailureType.HYDRAULIC_FAILURE,
            "SENSOR_FAILURE": FailureType.SENSOR_FAILURE,
        }
        if label in direct:
            return direct[label]

        heuristics = [
            ("overheat", FailureType.OVERHEATING),
            ("smoke", FailureType.OVERHEATING),
            ("vibration", FailureType.VIBRATION),
            ("bearing", FailureType.VIBRATION),
            ("voltage", FailureType.ELECTRICAL_FAILURE),
            ("current", FailureType.ELECTRICAL_FAILURE),
            ("hydraulic", FailureType.HYDRAULIC_FAILURE),
            ("pressure", FailureType.HYDRAULIC_FAILURE),
            ("sensor", FailureType.SENSOR_FAILURE),
        ]
        for term, failure_type in heuristics:
            if term in normalized:
                return failure_type
        return FailureType.UNKNOWN


nlp_service = NLPService()
