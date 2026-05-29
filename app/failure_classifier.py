"""
Failure phase classifier for trajectory-aware C-MAPSS replay.

This is intentionally sequence-based: it classifies progression from healthy
operation into degradation, pre-failure, and failure using temporal context.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from feature_pipeline import SequenceSummary, clamp_01
from schemas_v2 import FailurePhase
from sequence_store import TelemetryCycle


@dataclass(frozen=True)
class PhaseAssessment:
    phase: FailurePhase
    confidence: float
    signals: List[str]


class FailurePhaseClassifier:
    def classify(
        self,
        history: Sequence[TelemetryCycle],
        rul: float,
        anomaly_score: float,
        summary: SequenceSummary,
    ) -> PhaseAssessment:
        history_size = len(history)
        urgency = clamp_01(1.0 - min(1.0, float(rul) / 130.0))
        progression = clamp_01(
            0.45 * urgency + 0.35 * summary.degradation_score + 0.20 * anomaly_score
        )

        if history_size < 4 and progression < 0.2:
            return PhaseAssessment(FailurePhase.HEALTHY, 0.85, ["short history and low degradation"])

        if progression < 0.25:
            phase = FailurePhase.HEALTHY
        elif progression < 0.5:
            phase = FailurePhase.DEGRADING
        elif progression < 0.75:
            phase = FailurePhase.PRE_FAILURE
        else:
            phase = FailurePhase.FAILURE

        signals = self._signals(history, summary, rul, anomaly_score)
        confidence = clamp_01(0.55 + progression * 0.45)
        return PhaseAssessment(phase, confidence, signals)

    def _signals(
        self,
        history: Sequence[TelemetryCycle],
        summary: SequenceSummary,
        rul: float,
        anomaly_score: float,
    ) -> List[str]:
        signals = [
            f"degradation score={summary.degradation_score:.3f}",
            f"trend score={summary.trend_score:.3f}",
            f"acceleration score={summary.acceleration_score:.3f}",
            f"anomaly score={anomaly_score:.3f}",
            f"rul={rul:.1f}",
        ]

        if len(history) >= 3:
            recent_cycles = np.asarray([cycle.cycle for cycle in history[-3:]], dtype=float)
            signals.append(f"latest cycles={recent_cycles.tolist()}")

        return signals
