"""
Feature engineering for raw C-MAPSS telemetry.

This module computes all inference features directly from ordered telemetry
sequences. No synthetic physical states are assumed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from sequence_store import TelemetryCycle


USEFUL_SENSORS = [
    "sensor2",
    "sensor3",
    "sensor4",
    "sensor7",
    "sensor8",
    "sensor9",
    "sensor11",
    "sensor12",
    "sensor13",
    "sensor14",
    "sensor15",
    "sensor17",
    "sensor20",
    "sensor21",
]

FEATURE_COLUMNS = ["setting1", "setting2", "setting3", *USEFUL_SENSORS]
ROLLING_WINDOWS = (5, 10)


@dataclass(frozen=True)
class SequenceSummary:
    degradation_score: float
    trend_score: float
    acceleration_score: float
    regime_shift_score: float
    health_index: float
    usable_cycles: int


def clamp_01(value: float) -> float:
    try:
        value = float(value)
        if np.isnan(value) or np.isinf(value):
            return 0.0
        return max(0.0, min(1.0, value))
    except Exception:
        return 0.0


def _split_row(values: Sequence[float]) -> Tuple[List[float], List[float]]:
    row = list(values)
    if len(row) >= 24:
        return row[:3], row[3:24]
    if len(row) >= 21:
        return [0.0, 0.0, 0.0], row[:21]
    raise ValueError("Telemetry payload must contain at least 21 ordered values")


def _selected_sensor_series(history: Sequence[TelemetryCycle]) -> Dict[str, np.ndarray]:
    series: Dict[str, List[float]] = {sensor: [] for sensor in USEFUL_SENSORS}

    for cycle in history:
        _, sensors = _split_row(cycle.values)
        if len(sensors) < 21:
            continue
        for sensor_name in USEFUL_SENSORS:
            sensor_index = int(sensor_name.replace("sensor", "")) - 1
            series[sensor_name].append(float(sensors[sensor_index]))

    return {key: np.asarray(value, dtype=float) for key, value in series.items()}


def _safe_mean_std(values: np.ndarray) -> Tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    if values.size == 1:
        return float(values[-1]), 0.0
    return float(np.mean(values)), float(np.std(values))


def _trend(values: np.ndarray) -> float:
    if values.size < 3:
        return 0.0
    x = np.arange(values.size, dtype=float)
    slope = np.polyfit(x, values, 1)[0]
    return float(slope)


def _acceleration(values: np.ndarray) -> float:
    if values.size < 4:
        return 0.0
    deltas = np.diff(values)
    if deltas.size < 2:
        return 0.0
    accel = np.diff(deltas)
    return float(np.mean(np.abs(accel)))


class CMapssFeaturePipeline:
    """Builds model features and sequence summaries from raw telemetry."""

    def build_model_features(self, history: Sequence[TelemetryCycle]) -> List[float]:
        if not history:
            raise ValueError("history cannot be empty")

        current_settings, current_sensors = _split_row(history[-1].values)
        selected_sensor_values = [
            float(current_sensors[int(sensor.replace("sensor", "")) - 1])
            for sensor in USEFUL_SENSORS
        ]

        selected_series = _selected_sensor_series(history)

        features: List[float] = [*current_settings, *selected_sensor_values]
        for sensor_name in USEFUL_SENSORS:
            series = selected_series.get(sensor_name, np.asarray([], dtype=float))
            for window in ROLLING_WINDOWS:
                recent = series[-window:] if series.size else np.asarray([], dtype=float)
                mean_value, std_value = _safe_mean_std(recent)
                features.extend([mean_value, std_value])

        return features

    def summarize(self, history: Sequence[TelemetryCycle]) -> SequenceSummary:
        if not history:
            return SequenceSummary(0.0, 0.0, 0.0, 0.0, 1.0, 0)

        selected_series = _selected_sensor_series(history)
        trends: List[float] = []
        accelerations: List[float] = []
        regime_changes: List[float] = []

        for values in selected_series.values():
            if values.size < 3:
                continue

            baseline = values[: max(2, min(5, values.size // 3))]
            recent = values[-max(3, min(5, values.size)) :]
            trend = abs(_trend(recent))
            accel = _acceleration(recent)

            baseline_mean, baseline_std = _safe_mean_std(baseline)
            recent_mean, _ = _safe_mean_std(recent)
            normalized_shift = abs(recent_mean - baseline_mean) / (baseline_std + 1e-6)

            trends.append(trend)
            accelerations.append(accel)
            regime_changes.append(normalized_shift)

        if not trends:
            return SequenceSummary(0.0, 0.0, 0.0, 0.0, 1.0, len(history))

        trend_score = clamp_01(np.tanh(float(np.mean(trends)) * 3.0))
        acceleration_score = clamp_01(np.tanh(float(np.mean(accelerations)) * 4.0))
        regime_shift_score = clamp_01(np.tanh(float(np.mean(regime_changes)) * 0.4))

        degradation_score = clamp_01(
            0.4 * trend_score + 0.35 * acceleration_score + 0.25 * regime_shift_score
        )
        health_index = clamp_01(1.0 - degradation_score)

        return SequenceSummary(
            degradation_score=degradation_score,
            trend_score=trend_score,
            acceleration_score=acceleration_score,
            regime_shift_score=regime_shift_score,
            health_index=health_index,
            usable_cycles=len(history),
        )

    def build_model_input(self, history: Sequence[TelemetryCycle]) -> Tuple[List[float], SequenceSummary]:
        return self.build_model_features(history), self.summarize(history)
