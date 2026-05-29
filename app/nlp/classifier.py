"""TF-IDF + Logistic Regression failure classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .preprocessing import TextPreprocessor


MODEL_FILENAME = "nlp_failure_classifier.joblib"
METADATA_FILENAME = "nlp_metadata.json"


@dataclass(frozen=True)
class FailurePrediction:
    label: str
    confidence: float
    probabilities: Dict[str, float]


class FailureClassifierModel:
    """Encapsulates model training, persistence, and inference."""

    def __init__(self, model_dir: Path, preprocessor: Optional[TextPreprocessor] = None) -> None:
        self.model_dir = model_dir
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.preprocessor = preprocessor or TextPreprocessor()
        self.pipeline: Optional[Pipeline] = None
        self.metadata: Dict[str, object] = {}
        self.load()

    @property
    def model_path(self) -> Path:
        return self.model_dir / MODEL_FILENAME

    @property
    def metadata_path(self) -> Path:
        return self.model_dir / METADATA_FILENAME

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=5000,
                        min_df=1,
                        token_pattern=r"(?u)\b\w+\b",
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        multi_class="auto",
                    ),
                ),
            ]
        )

    def _prepare_texts(self, texts: Sequence[str]) -> List[str]:
        return [self.preprocessor.process(text).cleaned_text for text in texts]

    def train(self, texts: Sequence[str], labels: Sequence[str]) -> Dict[str, float]:
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if len(texts) < 6:
            raise ValueError("at least 6 labeled samples are required")

        cleaned_texts = self._prepare_texts(texts)
        x_train, x_test, y_train, y_test = train_test_split(
            cleaned_texts,
            labels,
            test_size=0.25,
            random_state=42,
            stratify=labels if len(set(labels)) > 1 else None,
        )

        pipeline = self._build_pipeline()
        pipeline.fit(x_train, y_train)

        train_predictions = pipeline.predict(x_train)
        test_predictions = pipeline.predict(x_test)

        metrics = {
            "train_accuracy": float(accuracy_score(y_train, train_predictions)),
            "validation_accuracy": float(accuracy_score(y_test, test_predictions)),
            "f1_score": float(f1_score(y_test, test_predictions, average="weighted")),
        }

        self.pipeline = pipeline
        self.metadata = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "samples": len(texts),
            "classes": list(pipeline.named_steps["clf"].classes_),
            "metrics": metrics,
        }
        self.save()
        return metrics

    def predict(self, text: str) -> FailurePrediction:
        if self.pipeline is None:
            return self._fallback_predict(text)

        cleaned_text = self.preprocessor.process(text).cleaned_text
        probabilities = self.pipeline.predict_proba([cleaned_text])[0]
        classes = list(self.pipeline.named_steps["clf"].classes_)
        ranked = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
        label, confidence = ranked[0]
        return FailurePrediction(
            label=str(label),
            confidence=float(confidence),
            probabilities={str(name): float(score) for name, score in ranked},
        )

    def save(self) -> None:
        if self.pipeline is None:
            return
        joblib.dump(self.pipeline, self.model_path)
        with self.metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(self.metadata, handle, indent=2)

    def load(self) -> None:
        if not self.model_path.exists():
            self.pipeline = None
            self.metadata = {}
            return

        self.pipeline = joblib.load(self.model_path)
        if self.metadata_path.exists():
            with self.metadata_path.open("r", encoding="utf-8") as handle:
                self.metadata = json.load(handle)

    def _fallback_predict(self, text: str) -> FailurePrediction:
        normalized = self.preprocessor.normalize(text)
        rules = {
            "OVERHEATING": ["overheat", "overheating", "smoke", "high temperature", "temperature spike"],
            "VIBRATION": ["vibration", "shaking", "unbalanced", "bearing", "noise"],
            "ELECTRICAL_FAILURE": ["electrical", "voltage", "current", "short circuit", "sensor fault"],
            "HYDRAULIC_FAILURE": ["hydraulic", "pressure", "leak", "fluid"],
            "SENSOR_FAILURE": ["sensor", "calibration", "reading stuck", "drift"],
        }

        best_label = "UNKNOWN"
        best_score = 0.15
        for label, patterns in rules.items():
            score = sum(1 for pattern in patterns if pattern in normalized)
            if score > best_score:
                best_label = label
                best_score = score

        confidence = min(0.55, 0.15 + 0.12 * best_score)
        probabilities = {name: 0.0 for name in [*rules.keys(), "UNKNOWN"]}
        probabilities[best_label] = confidence
        probabilities["UNKNOWN"] = 1.0 - confidence
        return FailurePrediction(best_label, confidence, probabilities)
