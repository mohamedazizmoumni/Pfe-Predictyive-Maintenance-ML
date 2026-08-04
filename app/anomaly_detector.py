"""
Trajectory-aware anomaly detection for C-MAPSS replay streams.

The detector scores deviations from expected degradation paths using only
ordered telemetry windows. No synthetic or injected physical state is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from feature_pipeline import CMapssFeaturePipeline, SequenceSummary, clamp_01
from schemas_v2 import AnomalyType
from sequence_store import TelemetryCycle


@dataclass(frozen=True)
class AnomalyAssessment:
    score: float
    anomaly_type: AnomalyType
    confidence: float
    signals: List[str]


class TrajectoryAnomalyDetector:
    """Scores sequence anomalies from rolling telemetry context."""

    def __init__(self):
        self.pipeline = CMapssFeaturePipeline()

    def detect(self, history: Sequence[TelemetryCycle], summary: SequenceSummary | None = None) -> AnomalyAssessment:
        if len(history) < 4:
            return AnomalyAssessment(0.0, AnomalyType.NONE, 0.0, ["insufficient history"])

        summary = summary or self.pipeline.summarize(history)

        trajectory_score, trajectory_signal = self._trajectory_deviation(history)
        accel_score, accel_signal = self._acceleration_change(history)
        regime_score, regime_signal = self._regime_change(history)

        weighted_score = clamp_01(
            0.4 * trajectory_score + 0.35 * accel_score + 0.25 * regime_score
        )

        signal_map = {
            AnomalyType.TRAJECTORY_DEVIATION: trajectory_score,
            AnomalyType.ACCELERATED_DEGRADATION: accel_score,
            AnomalyType.REGIME_CHANGE: regime_score,
        }
        anomaly_type = max(signal_map, key=signal_map.get)
        if weighted_score < 0.15:
            anomaly_type = AnomalyType.NONE

        confidence = clamp_01(0.5 + weighted_score * 0.5)
        signals = [trajectory_signal, accel_signal, regime_signal]

        return AnomalyAssessment(weighted_score, anomaly_type, confidence, signals)

    def _trajectory_deviation(self, history: Sequence[TelemetryCycle]) -> Tuple[float, str]:
        if len(history) < 6:
            return 0.0, "trajectory window too short"

        recent = history[-8:]
        current = recent[-1]
        values = np.asarray([cycle.values for cycle in recent], dtype=float)
        settings = values[:, :3]
        sensors = values[:, 3:24]

        residuals = []
        for sensor_index in range(sensors.shape[1]):
            series = sensors[:, sensor_index]
            x = np.arange(series.size, dtype=float)
            coeffs = np.polyfit(x, series, 1)
            expected = np.polyval(coeffs, x[-1])
            window_std = float(np.std(series)) + 1e-6
            residuals.append(abs(series[-1] - expected) / window_std)

        settings_shift = float(np.mean(np.abs(np.diff(settings, axis=0)))) if settings.shape[0] > 1 else 0.0
        score = clamp_01(np.tanh(float(np.mean(residuals)) * 0.35 + settings_shift * 0.15))
        signal = f"trajectory deviation score={score:.3f} on cycle {current.cycle}"
        return score, signal

    def _acceleration_change(self, history: Sequence[TelemetryCycle]) -> Tuple[float, str]:
        if len(history) < 5:
            return 0.0, "acceleration window too short"

        recent = np.asarray([cycle.values[3:24] for cycle in history[-5:]], dtype=float)
        if recent.shape[0] < 4:
            return 0.0, "acceleration window too short"

        diffs = np.diff(recent, axis=0)
        second_diff = np.diff(diffs, axis=0)
        score = clamp_01(np.tanh(float(np.mean(np.abs(second_diff))) * 2.5))
        signal = f"degradation acceleration score={score:.3f}"
        return score, signal

    def _regime_change(self, history: Sequence[TelemetryCycle]) -> Tuple[float, str]:
        if len(history) < 8:
            return 0.0, "regime window too short"

        recent = np.asarray([cycle.values[3:24] for cycle in history[-8:]], dtype=float)
        first_half = recent[:4]
        second_half = recent[4:]
        if first_half.size == 0 or second_half.size == 0:
            return 0.0, "regime window too short"

        shift = float(np.mean(np.abs(np.mean(second_half, axis=0) - np.mean(first_half, axis=0))))
        scale = float(np.mean(np.std(recent, axis=0)) + 1e-6)
        score = clamp_01(np.tanh((shift / scale) * 0.6))
        signal = f"regime change score={score:.3f}"
        return score, signal
