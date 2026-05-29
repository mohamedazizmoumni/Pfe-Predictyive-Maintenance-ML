"""
Trajectory-aware predictor for raw C-MAPSS replay streams.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from anomaly_detector import AnomalyAssessment, TrajectoryAnomalyDetector
from explainer import MaintenanceExplainer
from failure_classifier import FailurePhaseClassifier, PhaseAssessment
from feature_pipeline import CMapssFeaturePipeline, SequenceSummary, clamp_01
from fusion_engine import FusionEngine
from schemas_v2 import (
    AnomalyType,
    BatchTelemetryRequest,
    FailurePhase,
    PredictionResponseV2,
    TelemetryUpdate,
    VisionAssessment,
)
from sequence_store import SequenceStateStore, TelemetryCycle
from vision_service import VisionService


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
VERSION = "3.0.0"

logger = logging.getLogger(__name__)


class SequenceAwareRULPredictor:
    def __init__(self, history_window: int = 20):
        self.history_window = history_window
        self.sequence_store = SequenceStateStore(history_window=history_window)
        self.feature_pipeline = CMapssFeaturePipeline()
        self.anomaly_detector = TrajectoryAnomalyDetector()
        self.failure_classifier = FailurePhaseClassifier()
        self.fusion_engine = FusionEngine()
        self.vision_service = VisionService()
        self.explainer = MaintenanceExplainer()

        self.model = None
        self.scaler = None
        self.feature_names: List[str] = []
        self.metrics: Dict[str, float] = {}
        self.model_loaded = False
        self.startup_time = time.time()

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        try:
            self.model = joblib.load(MODEL_DIR / "ensemble_model.pkl")
            self.scaler = joblib.load(MODEL_DIR / "scaler.pkl")

            with open(MODEL_DIR / "feature_names.json", "r", encoding="utf-8") as handle:
                self.feature_names = json.load(handle)

            with open(MODEL_DIR / "metrics.json", "r", encoding="utf-8") as handle:
                self.metrics = json.load(handle)

            self.model_loaded = True
            logger.info("Loaded ensemble model with %s features", len(self.feature_names))
        except Exception as exc:
            logger.warning("Model artifacts not loaded: %s", exc)
            self.model_loaded = False

    @property
    def is_ready(self) -> bool:
        return True

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self.startup_time

    def ingest_and_predict(self, telemetry: TelemetryUpdate | Dict) -> PredictionResponseV2:
        if not isinstance(telemetry, TelemetryUpdate):
            telemetry = TelemetryUpdate.model_validate(telemetry)

        cycle_point = self.sequence_store.update(
            machine_id=str(telemetry.machineId),
            cycle=telemetry.cycle,
            values=telemetry.sensors,
            image_base64=telemetry.imageBase64,
        )
        return self.predict_from_state(cycle_point)

    def predict_batch(self, request: BatchTelemetryRequest | Dict) -> List[PredictionResponseV2]:
        if not isinstance(request, BatchTelemetryRequest):
            request = BatchTelemetryRequest.model_validate(request)
        return [self.ingest_and_predict(item) for item in request.telemetry]

    def predict_from_state(self, current: TelemetryCycle) -> PredictionResponseV2:
        history = self.sequence_store.get_history(current.machine_id)
        model_features, summary = self.feature_pipeline.build_model_input(history)

        anomaly = self.anomaly_detector.detect(history, summary)
        rul = self._predict_rul(history, model_features, summary, anomaly)
        phase = self.failure_classifier.classify(history, rul, anomaly.score, summary)
        vision = self.vision_service.analyze(current.image_base64)
        fusion = self.fusion_engine.fuse(rul, anomaly.score, phase.phase, vision)

        explanation = self.explainer.explain(
            machine_id=current.machine_id,
            cycle=current.cycle,
            rul=rul,
            anomaly_score=anomaly.score,
            anomaly_type=anomaly.anomaly_type.value,
            failure_phase=phase.phase,
            risk_level=fusion.risk_level,
            signals=self._compose_signals(history, summary, anomaly, phase),
            vision=vision,
        )

        return PredictionResponseV2(
            machineId=current.machine_id,
            cycle=current.cycle,
            rul=round(max(0.0, float(rul)), 2),
            anomalyScore=round(clamp_01(anomaly.score), 3),
            anomalyType=anomaly.anomaly_type,
            failurePhase=phase.phase,
            riskLevel=fusion.risk_level,
            vision=vision,
            explanation=explanation,
        )

    def _predict_rul(
        self,
        history: List[TelemetryCycle],
        model_features: List[float],
        summary: SequenceSummary,
        anomaly: AnomalyAssessment,
    ) -> float:
        sequence_rul = self._sequence_rul_estimate(summary, anomaly)
        model_rul = self._ensemble_rul_estimate(model_features) if self.model_loaded else sequence_rul

        history_weight = min(0.8, 0.45 + 0.02 * max(0, len(history) - 1))
        if not self.model_loaded:
            return sequence_rul

        return history_weight * sequence_rul + (1.0 - history_weight) * model_rul

    def _sequence_rul_estimate(self, summary: SequenceSummary, anomaly: AnomalyAssessment) -> float:
        max_life = 130.0
        degradation = clamp_01(
            0.45 * summary.degradation_score
            + 0.25 * summary.acceleration_score
            + 0.20 * summary.regime_shift_score
            + 0.10 * anomaly.score
        )
        return max(0.0, max_life * (1.0 - degradation))

    def _ensemble_rul_estimate(self, features: List[float]) -> float:
        try:
            if self.feature_names and len(self.feature_names) == len(features):
                vector = pd.DataFrame([features], columns=self.feature_names)
            else:
                vector = np.asarray([features], dtype=float)
            if self.scaler is not None:
                vector = self.scaler.transform(vector)
            prediction = float(self.model.predict(vector)[0])
            return max(0.0, prediction)
        except Exception as exc:
            logger.warning("Ensemble fallback failed: %s", exc)
            return 0.0

    def _compose_signals(
        self,
        history: List[TelemetryCycle],
        summary: SequenceSummary,
        anomaly: AnomalyAssessment,
        phase: PhaseAssessment,
    ) -> List[str]:
        signals = list(anomaly.signals[:2])
        signals.extend(
            [
                f"degradation={summary.degradation_score:.3f}",
                f"trend={summary.trend_score:.3f}",
                f"acceleration={summary.acceleration_score:.3f}",
                f"phase={phase.phase.value}",
                f"phase_confidence={phase.confidence:.3f}",
                f"history={len(history)}",
            ]
        )
        return signals


sequence_predictor = SequenceAwareRULPredictor()

