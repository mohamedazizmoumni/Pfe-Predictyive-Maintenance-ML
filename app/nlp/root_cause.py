"""Rule-based probable root cause inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class RootCauseAssessment:
    root_cause: str
    confidence: float
    signals: List[str]


class RootCauseDetector:
    def detect(self, text: str, failure_type: str, keywords: List[str]) -> RootCauseAssessment:
        normalized = text.lower()
        signals: List[str] = []

        candidates = [
            (
                ["overheating", "temperature spike", "smoke", "hot", "cooling"],
                "Possible cooling system degradation",
            ),
            (
                ["vibration", "bearing", "abnormal noise", "noise", "alignment", "motor"],
                "Possible bearing wear or motor misalignment",
            ),
            (
                ["hydraulic", "pressure", "leak", "leakage", "fluid"],
                "Possible hydraulic pressure loss or leakage",
            ),
            (
                ["electrical", "voltage", "current", "short circuit", "sensor fault", "sensor"],
                "Possible electrical fault or sensor malfunction",
            ),
            (
                ["drift", "calibration", "stuck reading", "inconsistent reading"],
                "Possible sensor calibration drift",
            ),
        ]

        best_cause = "Possible general equipment degradation"
        best_score = 0.12

        for terms, cause in candidates:
            score = sum(1 for term in terms if term in normalized or term in keywords)
            if score:
                signals.append(f"{cause}:{score}")
            if score > best_score:
                best_score = float(score)
                best_cause = cause

        if failure_type == "OVERHEATING" and "cooling" not in best_cause.lower():
            best_cause = "Possible cooling system degradation"
            best_score = max(best_score, 1.0)
        elif failure_type == "VIBRATION" and "bearing" not in best_cause.lower():
            best_cause = "Possible bearing wear"
            best_score = max(best_score, 1.0)
        elif failure_type == "HYDRAULIC_FAILURE" and "hydraulic" not in best_cause.lower():
            best_cause = "Possible hydraulic pressure loss or leakage"
            best_score = max(best_score, 1.0)
        elif failure_type == "ELECTRICAL_FAILURE" and "electrical" not in best_cause.lower():
            best_cause = "Possible electrical fault or sensor malfunction"
            best_score = max(best_score, 1.0)

        confidence = min(0.97, 0.3 + 0.22 * best_score)
        return RootCauseAssessment(root_cause=best_cause, confidence=confidence, signals=signals)
