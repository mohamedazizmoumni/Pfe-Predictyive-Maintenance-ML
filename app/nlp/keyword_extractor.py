"""Keyword extraction for maintenance texts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .classifier import FailureClassifierModel


DOMAIN_KEYWORDS: Dict[str, float] = {
    "overheating": 1.2,
    "temperature": 1.0,
    "temperature spike": 1.4,
    "smoke": 1.5,
    "vibration": 1.5,
    "abnormal noise": 1.3,
    "noise": 1.0,
    "bearing": 1.4,
    "motor": 1.0,
    "alignment": 1.1,
    "pressure": 1.4,
    "leakage": 1.5,
    "fluid": 1.0,
    "hydraulic": 1.3,
    "sensor": 1.2,
    "drift": 1.1,
    "voltage": 1.2,
    "current": 1.1,
    "circuit": 1.1,
    "cooling": 1.3,
    "bearing wear": 1.6,
    "motor misalignment": 1.4,
}


@dataclass(frozen=True)
class KeywordExtractionResult:
    keywords: List[str]
    scores: Dict[str, float]

    @property
    def relevance(self) -> float:
        if not self.scores:
            return 0.0
        return float(np.clip(sum(self.scores.values()) / max(1, len(self.scores)), 0.0, 1.0))


class KeywordExtractor:
    def extract(
        self,
        text: str,
        cleaned_text: str,
        classifier: Optional[FailureClassifierModel] = None,
        top_k: int = 6,
    ) -> KeywordExtractionResult:
        normalized = f"{text.lower()} {cleaned_text.lower()}"
        scores: Dict[str, float] = {}

        for keyword, weight in DOMAIN_KEYWORDS.items():
            if keyword in normalized:
                scores[keyword] = weight

        if classifier is not None and classifier.pipeline is not None:
            try:
                vectorizer = classifier.pipeline.named_steps["tfidf"]
                model = classifier.pipeline.named_steps["clf"]
                matrix = vectorizer.transform([cleaned_text])
                feature_names = np.asarray(vectorizer.get_feature_names_out())
                probabilities = classifier.pipeline.predict_proba([cleaned_text])[0]
                class_index = int(np.argmax(probabilities))
                if model.coef_.shape[0] == 1:
                    coefs = model.coef_[0]
                else:
                    coefs = model.coef_[class_index]
                row = matrix.toarray()[0] if hasattr(matrix, "toarray") else np.asarray(matrix)[0]
                non_zero = np.where(row > 0)[0]
                contributions: List[Tuple[str, float]] = []
                for idx in non_zero:
                    term = feature_names[idx]
                    contribution = float(max(0.0, row[idx] * coefs[idx]))
                    if contribution > 0:
                        contributions.append((term, contribution))

                contributions.sort(key=lambda item: item[1], reverse=True)
                for term, contribution in contributions[:top_k]:
                    scores.setdefault(term, float(contribution))
            except Exception:
                pass

        if not scores:
            fallback_terms = [term for term in cleaned_text.split() if len(term) > 2]
            for term in fallback_terms[:top_k]:
                scores[term] = 0.1

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        keywords = [keyword for keyword, _ in ranked[:top_k]]
        return KeywordExtractionResult(keywords=keywords, scores=dict(ranked[:top_k]))
