"""
Human-readable explanation builder for trajectory-aware predictions.
"""

from __future__ import annotations

from typing import List

from schemas_v2 import FailurePhase, RiskLevel


class MaintenanceExplainer:
    def explain(
        self,
        machine_id: str,
        cycle: int,
        rul: float,
        anomaly_score: float,
        anomaly_type: str,
        failure_phase: FailurePhase,
        risk_level: RiskLevel,
        signals: List[str],
        key_drivers: List[str] | None = None,
    ) -> str:
        key_signal_text = "; ".join(signals[:4]) if signals else "no strong secondary signals"
        drivers_text = (
            "; ".join(key_drivers) if key_drivers else "no trained feature-importance data available"
        )

        return (
            f"machine={machine_id} cycle={cycle} rul={rul:.1f} anomaly={anomaly_score:.3f} "
            f"anomalyType={anomaly_type} phase={failure_phase.value} risk={risk_level.value}; "
            f"signals: {key_signal_text}; "
            f"top model drivers: {drivers_text}"
        )

