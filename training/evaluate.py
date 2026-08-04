"""
Evaluate the trained RUL ensemble against the official, held-out C-MAPSS
FD001 test set (test_FD001.txt + RUL_FD001.txt) — engines the model has
never seen in any form, not a split of the training file.

Standard C-MAPSS test protocol: each test engine's trajectory is truncated
before failure; RUL_FD001.txt gives the true remaining cycles as of that
last recorded cycle. Evaluate on exactly that last row per engine.

Run from training/ after train.py has produced models/scaler.pkl etc.:
    python evaluate.py
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from feature_engineering import load_dataset, add_rolling_features

DATA_DIR = Path('../data')
MODEL_DIR = Path('../models')
MAX_RUL = 130


def load_official_test_set():
    test_df = load_dataset(DATA_DIR / 'test_FD001.txt')
    test_df = add_rolling_features(test_df, windows=[5, 10])

    # One true-RUL value per engine, in unit_id order (1..N) — the official
    # ground truth for "cycles remaining after the last recorded reading".
    true_rul = pd.read_csv(DATA_DIR / 'RUL_FD001.txt', header=None,
                            names=['RUL']).squeeze('columns').values

    # The prediction target: the LAST recorded cycle per engine, matching
    # what RUL_FD001.txt's ground truth is relative to.
    last_cycles = test_df.groupby('unit_id').tail(1).sort_values('unit_id')

    if len(last_cycles) != len(true_rul):
        raise ValueError(
            f"Engine count mismatch: {len(last_cycles)} test engines vs "
            f"{len(true_rul)} RUL ground-truth rows"
        )

    return last_cycles, true_rul


def main():
    print("📂 Loading official held-out test set (test_FD001.txt)...")
    last_cycles, true_rul = load_official_test_set()

    with open(MODEL_DIR / 'feature_names.json') as f:
        feature_cols = json.load(f)

    scaler = joblib.load(MODEL_DIR / 'scaler.pkl')
    ensemble = joblib.load(MODEL_DIR / 'ensemble_model.pkl')

    X_test = last_cycles[feature_cols].copy()
    X_test[feature_cols] = scaler.transform(X_test[feature_cols])

    preds = ensemble.predict(X_test.values)
    preds = np.clip(preds, 0, MAX_RUL)

    mae = mean_absolute_error(true_rul, preds)
    rmse = np.sqrt(mean_squared_error(true_rul, preds))
    r2 = r2_score(true_rul, preds)

    print(f"\n📊 Official test set metrics ({len(true_rul)} unseen engines):")
    print(f"   MAE:  {mae:.2f}")
    print(f"   RMSE: {rmse:.2f}")
    print(f"   R²:   {r2:.4f}")

    metrics = {'mae': round(float(mae), 4), 'rmse': round(float(rmse), 4), 'r2': round(float(r2), 4)}
    with open(MODEL_DIR / 'official_test_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n💾 Saved to {MODEL_DIR}/official_test_metrics.json")

    return metrics


if __name__ == '__main__':
    main()
