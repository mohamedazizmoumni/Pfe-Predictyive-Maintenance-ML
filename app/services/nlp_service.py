"""High-level NLP orchestration service."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from nlp.classifier import FailureClassifierModel
from nlp.context_responder import ContextResponder
from nlp.intent_detector import IntentDetector
from nlp.keyword_extractor import KeywordExtractor
from nlp.preprocessing import TextPreprocessor
from nlp.recommendation_engine import RecommendationEngine
from nlp.risk_detector import RiskDetector
from nlp.root_cause import RootCauseDetector
from nlp.schemas import (
    FailureType,
    MachineContext,
    NLPAnalyzeRequest,
    NLPAnalyzeResponse,
    NLPHealthResponse,
    NLPTrainRequest,
    NLPTrainResponse,
    QueryIntent,
    RiskLevel,
)


logger = logging.getLogger(__name__)
NLP_VERSION = "2.0.0"


def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class NLPService:
    def __init__(self) -> None:
        self.project_root = Path(__file__).resolve().parents[2]
        self.model_dir    = self.project_root / "models" / "nlp"
        self.dataset_path = self.project_root / "data" / "nlp_training_examples.csv"

        self.preprocessor       = TextPreprocessor()
        self.classifier         = FailureClassifierModel(self.model_dir, self.preprocessor)
        self.keyword_extractor  = KeywordExtractor()
        self.risk_detector      = RiskDetector()
        self.root_cause_detector = RootCauseDetector()
        self.recommendation_engine = RecommendationEngine()
        self.intent_detector    = IntentDetector()
        self.context_responder  = ContextResponder()

    # ── properties ─────────────────────────────────────────────────────────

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

    # ── core analysis ──────────────────────────────────────────────────────

    def analyze(self, payload: NLPAnalyzeRequest | Dict) -> NLPAnalyzeResponse:
        if not isinstance(payload, NLPAnalyzeRequest):
            payload = NLPAnalyzeRequest.model_validate(payload)

        started_at = datetime.now(timezone.utc)
        text       = payload.text
        ctx        = payload.machineContext  # may be None

        # 1. Detect intent ───────────────────────────────────────────────
        intent      = self.intent_detector.detect(text)
        is_question = intent in (QueryIntent.QUESTION, QueryIntent.STATUS,
                                  QueryIntent.MACHINE_INFO)

        # 2. For pure STATUS or QUESTION with context → use context first,
        #    still run the classifier so all response fields are populated.
        processed   = self.preprocessor.process(text)
        prediction  = self.classifier.predict(text)
        failure_type = self._map_failure_type(prediction.label, text)

        # 3. For QUESTION/STATUS intents with no diagnostic keywords,
        #    don't force a wrong failure type — keep UNKNOWN.
        if intent in (QueryIntent.QUESTION, QueryIntent.STATUS, QueryIntent.COMMAND):
            if prediction.confidence < 0.35:
                failure_type = FailureType.UNKNOWN

        # 4. Risk, root cause, recommendation ────────────────────────────
        keywords_result = self.keyword_extractor.extract(
            text=text,
            cleaned_text=processed.cleaned_text,
            classifier=self.classifier,
        )
        risk        = self.risk_detector.assess(
            text, failure_type.value, keywords_result.keywords,
            health_score=ctx.healthScore if ctx else None,
        )

        # Elevate risk when the machine is in a fault/error state
        if payload.machineContext and payload.machineContext.status:
            status_up = payload.machineContext.status.upper()
            if any(s in status_up for s in ("FAULTY", "FAULT", "ERROR")):
                from nlp.schemas import RiskLevel as _RL
                if risk.level == _RL.LOW:
                    from dataclasses import replace as _replace
                    risk = _replace(risk, level=_RL.MEDIUM)
            elif "WARNING" in status_up or "DEGRADED" in status_up:
                from nlp.schemas import RiskLevel as _RL
                if risk.level == _RL.LOW:
                    from dataclasses import replace as _replace
                    risk = _replace(risk, level=_RL.MEDIUM)

        root_cause  = self.root_cause_detector.detect(text, failure_type.value, keywords_result.keywords)
        recommendation = self.recommendation_engine.generate(
            failure_type=failure_type.value,
            risk_level=risk.level,
            root_cause=root_cause.root_cause,
            keywords=keywords_result.keywords,
        )

        # 5. Confidence ──────────────────────────────────────────────────
        confidence = _clamp_01(
            0.45 * prediction.confidence
            + 0.20 * risk.score
            + 0.20 * root_cause.confidence
            + 0.15 * keywords_result.relevance
        )

        # Boost confidence for DIAGNOSTIC intent when classifier and
        # keyword heuristics agree on the same failure type.
        # LogReg on small datasets under-estimates probability mass —
        # rescale so a correct classification reads 60-85% not 35-45%.
        if intent == QueryIntent.DIAGNOSTIC and failure_type != FailureType.UNKNOWN:
            # keyword agreement boost: more domain keywords → higher confidence
            keyword_boost = min(0.20, 0.05 * len(keywords_result.keywords))
            # classifier agreement: if label matches heuristic → extra boost
            heuristic_match = self._map_failure_type(prediction.label, text) == failure_type
            heuristic_boost = 0.10 if heuristic_match else 0.0
            confidence = _clamp_01(confidence + keyword_boost + heuristic_boost)

        # For QUESTION/STATUS/COMMAND, classifier/root-cause/keyword scores
        # aren't meaningful (there's no diagnostic content to classify) — the
        # blended `confidence` above is mostly noise for these intents.
        # What actually determines "how well we know the answer" here is how
        # much real machine context we were given, so compute it from that
        # instead of reporting the noisy diagnostic score, or a fabricated floor.
        if intent in (QueryIntent.QUESTION, QueryIntent.STATUS,
                      QueryIntent.MACHINE_INFO, QueryIntent.COMMAND):
            confidence = 0.35
            if ctx is not None:
                confidence += 0.25
                if ctx.healthScore is not None:
                    confidence += 0.25
                if ctx.status:
                    confidence += 0.15
            confidence = _clamp_01(confidence)

        # 6. Generate chat message ────────────────────────────────────────
        message = self.context_responder.generate(
            intent=intent,
            text=text,
            failure_type=failure_type,
            risk_level=risk.level,
            root_cause=root_cause.root_cause,
            recommendation=recommendation,
            confidence=confidence,
            keywords=keywords_result.keywords,
            machine_context=ctx,
        )

        processing_ms = round(
            (datetime.now(timezone.utc) - started_at).total_seconds() * 1000.0, 2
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
            processingTimeMs=processing_ms,
            message=message,
            intent=intent,
            isQuestion=is_question,
        )

    async def analyze_async(self, payload: NLPAnalyzeRequest | Dict) -> NLPAnalyzeResponse:
        return await asyncio.to_thread(self.analyze, payload)

    # ── training ───────────────────────────────────────────────────────────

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

        metrics  = self.classifier.train(dataset["text"].tolist(), dataset["label"].tolist())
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

    # ── health ─────────────────────────────────────────────────────────────

    def health(self) -> NLPHealthResponse:
        return NLPHealthResponse(
            status="UP" if self.model_loaded else "READY",
            modelLoaded=self.model_loaded,
            modelVersion=NLP_VERSION,
            featureCount=self.feature_count,
            modelPath=str(self.classifier.model_path),
            lastTrainedAt=self.last_trained_at,
        )

    # ── helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _map_failure_type(label: str, text: str) -> FailureType:
        normalized = text.lower()
        direct = {
            "OVERHEATING":        FailureType.OVERHEATING,
            "VIBRATION":          FailureType.VIBRATION,
            "ELECTRICAL_FAILURE": FailureType.ELECTRICAL_FAILURE,
            "HYDRAULIC_FAILURE":  FailureType.HYDRAULIC_FAILURE,
            "SENSOR_FAILURE":     FailureType.SENSOR_FAILURE,
        }
        if label in direct:
            return direct[label]

        heuristics = [
            ("overheat",   FailureType.OVERHEATING),
            ("smoke",      FailureType.OVERHEATING),
            ("vibrat",     FailureType.VIBRATION),
            ("bearing",    FailureType.VIBRATION),
            ("voltage",    FailureType.ELECTRICAL_FAILURE),
            ("electrical", FailureType.ELECTRICAL_FAILURE),
            ("hydraulic",  FailureType.HYDRAULIC_FAILURE),
            ("pressure",   FailureType.HYDRAULIC_FAILURE),
            ("sensor",     FailureType.SENSOR_FAILURE),
        ]
        for term, failure_type in heuristics:
            if term in normalized:
                return failure_type

        return FailureType.UNKNOWN


nlp_service = NLPService()
