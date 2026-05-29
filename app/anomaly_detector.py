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
"""
Physics-aware anomaly detection engine.

Detects anomalies based on:
1. Temporal inconsistency (sudden acceleration)
2. Physics correlation failures (temp vs wear mismatch)
3. Degradation trajectory deviations
4. Multi-signal correlation analysis
"""

import numpy as np
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from schemas_v2 import AnomalyType
import logging

logger = logging.getLogger(__name__)


def safe_float(x, default=0.0) -> float:
    """Safely convert to float, handling NaN and Infinity."""
    try:
        x = float(x)
        if np.isnan(x) or np.isinf(x):
            return default
        return x
    except (TypeError, ValueError):
        return default


def clamp_01(x: float) -> float:
    """Clamp value to [0.0, 1.0] range."""
    return max(0.0, min(1.0, safe_float(x, 0.0)))


@dataclass
class AnomalySignal:
    """Individual anomaly signal"""
    type: AnomalyType
    score: float  # 0-1
    description: str
    severity: float  # 0-1


class PhysicsAwareAnomalyDetector:
    """
    Detects anomalies in physics-based degradation patterns.
    
    Key insight: This is NOT random sensor noise detection.
    We're looking for deviations from expected degradation physics.
    """
    
    def __init__(self, history_window: int = 20):
        self.history_window = history_window
        
        # Per-machine historical data
        self._history: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=history_window)
        )
        
        # Physics-based thresholds (tuned for degradation patterns)
        self.thresholds = {
            'wear_acceleration': 0.05,      # Max wear increase per cycle
            'thermal_acceleration': 0.08,   # Max thermal stress increase
            'vibration_wear_ratio': 2.5,    # Expected vibration/wear correlation
            'temp_wear_ratio': 1.8,         # Expected temp/wear correlation
            'efficiency_drop_rate': 0.03,   # Max efficiency drop per cycle
            'lubrication_drop_rate': 0.02,  # Max lubrication decrease
        }
    
    def detect(self, telemetry: dict, machine_id: int) -> Tuple[float, AnomalyType, List[str]]:
        """
        Detect anomalies in current telemetry.
        
        Returns:
            (anomaly_probability, anomaly_type, signals)
            All values are guaranteed to be valid (probability in [0, 1])
        """
        try:
            # Store current reading
            self._history[machine_id].append(telemetry)
            
            history = list(self._history[machine_id])
            
            if len(history) < 3:
                # Not enough history for temporal analysis
                return 0.0, AnomalyType.NONE, []
            
            # Run all anomaly detectors
            signals = []
            
            # 1. Temporal inconsistency (acceleration detection)
            temporal_signals = self._detect_temporal_anomalies(history)
            signals.extend(temporal_signals)
            
            # 2. Physics correlation failures
            physics_signals = self._detect_physics_anomalies(history)
            signals.extend(physics_signals)
            
            # 3. Degradation trajectory deviation
            trajectory_signals = self._detect_trajectory_anomalies(history)
            signals.extend(trajectory_signals)
            
            # 4. Multi-signal correlation
            correlation_signals = self._detect_correlation_anomalies(history)
            signals.extend(correlation_signals)
            
            # Aggregate anomaly score
            if not signals:
                return 0.0, AnomalyType.NONE, []
            
            # Weighted average of signal scores (ensure valid range)
            anomaly_score = clamp_01(np.mean([s.score for s in signals]))
            
            # Determine primary anomaly type (highest severity)
            primary_anomaly = max(signals, key=lambda s: s.severity)
            
            # Extract descriptions
            descriptions = [s.description for s in signals]
            
            return anomaly_score, primary_anomaly.type, descriptions
            
        except Exception as e:
            logger.error(f"Error in anomaly detection: {e}", exc_info=True)
            # Return safe defaults
            return 0.0, AnomalyType.NONE, []
    
    def _detect_temporal_anomalies(self, history: List[dict]) -> List[AnomalySignal]:
        """Detect sudden acceleration in degradation."""
        signals = []
        
        if len(history) < 5:
            return signals
        
        # Analyze bearing wear acceleration
        wear_values = [h['bearingWear'] for h in history[-5:]]
        wear_deltas = np.diff(wear_values)
        
        if len(wear_deltas) >= 2:
            # Second derivative (acceleration)
            wear_accel = np.diff(wear_deltas)
            max_accel = np.max(np.abs(wear_accel))
            
            if max_accel > self.thresholds['wear_acceleration']:
                score = min(1.0, max_accel / (self.thresholds['wear_acceleration'] * 2))
                signals.append(AnomalySignal(
                    type=AnomalyType.ACCELERATED_DEGRADATION,
                    score=score,
                    description=f"Bearing wear accelerating abnormally (rate: {max_accel:.3f})",
                    severity=score * 0.9
                ))
        
        # Analyze thermal stress acceleration
        thermal_values = [h['thermalStress'] for h in history[-5:]]
        thermal_deltas = np.diff(thermal_values)
        
        if len(thermal_deltas) >= 1:
            max_thermal_delta = np.max(thermal_deltas)
            
            if max_thermal_delta > self.thresholds['thermal_acceleration']:
                score = min(1.0, max_thermal_delta / (self.thresholds['thermal_acceleration'] * 2))
                signals.append(AnomalySignal(
                    type=AnomalyType.THERMAL_SPIKE,
                    score=score,
                    description=f"Thermal stress rising faster than expected (Δ: {max_thermal_delta:.3f})",
                    severity=score * 0.85
                ))
        
        # Analyze efficiency drop acceleration
        efficiency_values = [h['efficiency'] for h in history[-5:]]
        efficiency_deltas = np.diff(efficiency_values)
        
        if len(efficiency_deltas) >= 1:
            max_efficiency_drop = np.max(np.abs(efficiency_deltas))
            
            if max_efficiency_drop > self.thresholds['efficiency_drop_rate']:
                score = min(1.0, max_efficiency_drop / (self.thresholds['efficiency_drop_rate'] * 2))
                signals.append(AnomalySignal(
                    type=AnomalyType.EFFICIENCY_DROP,
                    score=score,
                    description=f"Efficiency dropping faster than normal (Δ: {max_efficiency_drop:.3f})",
                    severity=score * 0.8
                ))
        
        return signals
    
    def _detect_physics_anomalies(self, history: List[dict]) -> List[AnomalySignal]:
        """Detect physics correlation failures."""
        signals = []
        
        current = history[-1]
        
        # Expected physics: vibration should correlate with bearing wear
        wear = current['bearingWear']
        vibration = current['vibration']
        
        if wear > 0.3:  # Only check when wear is significant
            expected_vibration = wear * 0.8  # Simplified physics model
            vibration_ratio = vibration / (expected_vibration + 1e-6)
            
            if vibration_ratio > self.thresholds['vibration_wear_ratio']:
                score = min(1.0, (vibration_ratio - self.thresholds['vibration_wear_ratio']) / 2.0)
                signals.append(AnomalySignal(
                    type=AnomalyType.VIBRATION_ANOMALY,
                    score=score,
                    description=f"Vibration inconsistent with wear level (ratio: {vibration_ratio:.2f})",
                    severity=score * 0.85
                ))
        
        # Expected physics: temperature should correlate with thermal stress
        thermal_stress = current['thermalStress']
        temperature = current['temperature']
        
        if thermal_stress > 0.3:
            expected_temp = 20 + thermal_stress * 60  # Simplified: 20°C base + stress effect
            temp_deviation = abs(temperature - expected_temp) / expected_temp
            
            if temp_deviation > 0.25:  # 25% deviation threshold
                score = min(1.0, temp_deviation / 0.5)
                signals.append(AnomalySignal(
                    type=AnomalyType.THERMAL_SPIKE,
                    score=score,
                    description=f"Temperature deviation from thermal stress model ({temp_deviation*100:.1f}%)",
                    severity=score * 0.75
                ))
        
        return signals
    
    def _detect_trajectory_anomalies(self, history: List[dict]) -> List[AnomalySignal]:
        """Detect deviations from expected degradation trajectory."""
        signals = []
        
        if len(history) < 10:
            return signals
        
        # Fit linear trend to bearing wear over last 10 cycles
        wear_values = np.array([h['bearingWear'] for h in history[-10:]])
        cycles = np.arange(len(wear_values))
        
        # Linear regression
        coeffs = np.polyfit(cycles, wear_values, 1)
        expected_wear = np.polyval(coeffs, cycles[-1])
        actual_wear = wear_values[-1]
        
        # Check deviation from trend
        deviation = abs(actual_wear - expected_wear)
        
        if deviation > 0.08:  # Significant deviation threshold
            score = min(1.0, deviation / 0.15)
            signals.append(AnomalySignal(
                type=AnomalyType.ACCELERATED_DEGRADATION,
                score=score,
                description=f"Bearing wear deviating from expected trajectory (Δ: {deviation:.3f})",
                severity=score * 0.9
            ))
        
        return signals
    
    def _detect_correlation_anomalies(self, history: List[dict]) -> List[AnomalySignal]:
        """Detect multi-signal correlation failures."""
        signals = []
        
        if len(history) < 10:
            return signals
        
        # Extract recent signals
        wear = np.array([h['bearingWear'] for h in history[-10:]])
        vibration = np.array([h['vibration'] for h in history[-10:]])
        thermal = np.array([h['thermalStress'] for h in history[-10:]])
        
        # Expected: wear and vibration should be correlated
        if np.std(wear) > 0.01 and np.std(vibration) > 0.01:
            correlation = np.corrcoef(wear, vibration)[0, 1]
            
            if correlation < 0.5:  # Weak correlation is suspicious
                score = 1.0 - correlation
                signals.append(AnomalySignal(
                    type=AnomalyType.CORRELATION_FAILURE,
                    score=score,
                    description=f"Wear-vibration correlation breakdown (r={correlation:.2f})",
                    severity=score * 0.7
                ))
        
        # Expected: wear and thermal stress should be correlated
        if np.std(wear) > 0.01 and np.std(thermal) > 0.01:
            correlation = np.corrcoef(wear, thermal)[0, 1]
            
            if correlation < 0.4:
                score = 1.0 - correlation
                signals.append(AnomalySignal(
                    type=AnomalyType.CORRELATION_FAILURE,
                    score=score,
                    description=f"Wear-thermal correlation breakdown (r={correlation:.2f})",
                    severity=score * 0.65
                ))
        
        return signals
    
    def get_severity(self, anomaly_probability: float, 
                     failure_probability: float,
                     rul: float) -> float:
        """
        Calculate overall severity score.
        
        Combines:
        - Anomaly probability
        - Failure probability
        - Urgency (based on RUL)
        
        Returns value in [0.0, 1.0] range.
        """
        try:
            # Ensure inputs are valid
            anomaly_probability = clamp_01(anomaly_probability)
            failure_probability = clamp_01(failure_probability)
            rul = max(0.0, safe_float(rul, 100.0))
            
            # Urgency increases as RUL decreases
            urgency = clamp_01(1.0 - min(1.0, rul / 200.0))
            
            # Weighted combination
            severity = (
                0.4 * anomaly_probability +
                0.4 * failure_probability +
                0.2 * urgency
            )
            
            return clamp_01(severity)
            
        except Exception as e:
            logger.warning(f"Error calculating severity: {e}")
            return 0.5  # Default to medium severity
