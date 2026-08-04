"""
Final risk fusion layer.

Combines telemetry anomaly score, RUL, and failure phase into a single
operational risk output.
"""

from __future__ import annotations

from dataclasses import dataclass

from feature_pipeline import clamp_01
from schemas_v2 import FailurePhase, RiskLevel


@dataclass(frozen=True)
class FusionResult:
    risk_level: RiskLevel
    risk_score: float
    explanation: str


class FusionEngine:
    def fuse(
        self,
        rul: float,
        anomaly_score: float,
        failure_phase: FailurePhase,
    ) -> FusionResult:
        urgency = clamp_01(1.0 - min(1.0, float(rul) / 130.0))
        phase_weight = {
            FailurePhase.HEALTHY: 0.1,
            FailurePhase.DEGRADING: 0.35,
            FailurePhase.PRE_FAILURE: 0.7,
            FailurePhase.FAILURE: 1.0,
        }[failure_phase]

        risk_score = clamp_01(
            0.40 * urgency + 0.35 * anomaly_score + 0.25 * phase_weight
        )

        if risk_score < 0.25:
            level = RiskLevel.LOW
        elif risk_score < 0.5:
            level = RiskLevel.MEDIUM
        elif risk_score < 0.75:
            level = RiskLevel.HIGH
        else:
            level = RiskLevel.CRITICAL

        explanation = (
            f"risk={risk_score:.3f} from urgency={urgency:.3f}, anomaly={anomaly_score:.3f}, "
            f"phase={failure_phase.value}"
        )

        return FusionResult(level, risk_score, explanation)
