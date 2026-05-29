"""
Loads trained model + scaler, handles real-time inference.
Bridges the gap between raw 24-feature input and the 45-feature
trained model by computing rolling stats from recent history.
"""

import json
import joblib
import numpy as np
from collections import defaultdict, deque
from pathlib import Path
from typing import List

MODEL_DIR = Path('../models')
VERSION = "2.0.0"


class RULPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names: List[str] = []
        self.metrics = {}
        self.model_loaded = False

        # Per-machine rolling window history
        # key: machine_id → deque of recent raw readings
        self._history: dict = defaultdict(lambda: deque(maxlen=10))

        self._load()

    def _load(self):
        try:
            self.model = joblib.load(MODEL_DIR / 'ensemble_model.pkl')
            self.scaler = joblib.load(MODEL_DIR / 'scaler.pkl')
            with open(MODEL_DIR / 'feature_names.json') as f:
                self.feature_names = json.load(f)
            with open(MODEL_DIR / 'metrics.json') as f:
                self.metrics = json.load(f)
            self.model_loaded = True
            print(f"✅ Model loaded — {len(self.feature_names)} features")
        except Exception as e:
            print(f"❌ Model load failed: {e}")
            self.model_loaded = False

    @property
    def feature_count(self) -> int:
        return len(self.feature_names)

    def predict(self, features: List[List[float]],
                machine_id: int = 0) -> List[float]:
        """
        Accept 24 normalized features from Java backend.
        Expand to full feature vector using rolling history.
        """
        if not self.model_loaded:
            raise RuntimeError("Model is not loaded")

        results = []
        for raw_row in features:
            # Store raw reading in machine's rolling history
            self._history[machine_id].append(raw_row)

            # Build full feature vector with rolling stats
            full_features = self._expand_features(machine_id, raw_row)

            # Scale
            X = np.array([full_features])
            X_scaled = self.scaler.transform(X)

            # Predict
            rul = float(self.model.predict(X_scaled)[0])
            rul = max(0.0, rul)   # RUL can't be negative
            results.append(round(rul, 2))

        return results

    def _expand_features(self, machine_id: int,
                          current: List[float]) -> List[float]:
        """
        Given 24 base features, produce the full 45-feature vector
        (17 base + 28 rolling) that the trained model expects.
        
        Base features layout (24 total):
          [0]  setting1
          [1]  setting2
          [2]  setting3
          [3..16] sensor1..sensor14 (after dropping low-variance sensors)
          [17..23] remaining sensors
        
        We use the useful sensor indices (matching training DROP_SENSORS logic).
        """
        history = list(self._history[machine_id])

        # Indices of the 17 useful features in the 24-feature input
        # (3 settings + 14 of 21 sensors, same DROP_SENSORS as training)
        USEFUL_INDICES = list(range(3)) + [
            i + 3 for i in range(21)
            if f'sensor{i+1}' not in
            ['sensor1', 'sensor5', 'sensor6', 'sensor10',
             'sensor16', 'sensor18', 'sensor19']
        ]

        base = [current[i] for i in USEFUL_INDICES]  # 17 values

        # Rolling stats over last 5 and 10 readings
        rolling_feats = []
        for idx in USEFUL_INDICES:
            vals = [h[idx] for h in history[-10:]] if len(history) >= 1 else [current[idx]]

            # Window 5
            w5 = vals[-5:] if len(vals) >= 5 else vals
            rolling_feats.append(np.mean(w5))
            rolling_feats.append(np.std(w5) if len(w5) > 1 else 0.0)

            # Window 10
            w10 = vals[-10:] if len(vals) >= 10 else vals
            rolling_feats.append(np.mean(w10))
            rolling_feats.append(np.std(w10) if len(w10) > 1 else 0.0)

        # 17 base + (17 * 4 rolling) = 17 + 28 = 45 features
        return base + rolling_feats


# Singleton — shared across all requests
predictor = RULPredictor()