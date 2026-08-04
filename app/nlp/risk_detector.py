"""Risk scoring heuristics for maintenance text."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .schemas import RiskLevel


@dataclass(frozen=True)
class RiskAssessment:
    level: RiskLevel
    score: float
    signals: List[str]


class RiskDetector:
    HIGH_TERMS = {
        "smoke": 0.3,
        "fire": 0.35,
        "overheating": 0.28,
        "strong overheating": 0.35,
        "temperature spike": 0.22,
        "critical": 0.25,
        "shutdown": 0.25,
        "leakage": 0.22,
        "failure": 0.18,
    }

    LOW_TERMS = {
        "minor": -0.18,
        "slight": -0.12,
        "monitor": -0.08,
        "check later": -0.08,
        "noise": 0.08,
    }

    FAILURE_BASE = {
        "OVERHEATING": 0.22,
        "VIBRATION": 0.18,
        "ELECTRICAL_FAILURE": 0.2,
        "HYDRAULIC_FAILURE": 0.22,
        "SENSOR_FAILURE": 0.16,
        "UNKNOWN": 0.12,
    }

    def assess(
        self,
        text: str,
        failure_type: str,
        keywords: List[str],
        health_score: Optional[float] = None,
    ) -> RiskAssessment:
        normalized = text.lower()
        score = self.FAILURE_BASE.get(failure_type, 0.12)
        signals: List[str] = [f"base={score:.2f}"]

        for term, weight in self.HIGH_TERMS.items():
            if term in normalized:
                score += weight
                signals.append(f"high:{term}")

        for term, weight in self.LOW_TERMS.items():
            if term in normalized:
                score += weight
                signals.append(f"low:{term}")

        if any(keyword in {"smoke", "critical", "shutdown"} for keyword in keywords):
            score += 0.15
            signals.append("keyword escalation")

        # A critically/poorly low health score implies real risk even when the
        # user's message itself carries no diagnostic keywords (e.g. "how is it doing").
        if health_score is not None:
            if health_score < 40:
                score = max(score, 0.70)
                signals.append(f"health_score={health_score:.0f} critical")
            elif health_score < 60:
                score = max(score, 0.40)
                signals.append(f"health_score={health_score:.0f} poor")

        score = max(0.0, min(1.0, score))
        if score < 0.34:
            level = RiskLevel.LOW
        elif score < 0.67:
            level = RiskLevel.MEDIUM
        else:
            level = RiskLevel.HIGH

        return RiskAssessment(level=level, score=score, signals=signals)
