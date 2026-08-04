"""
Train XGBoost + Random Forest on C-MAPSS FD001.
Saves: models/xgb_model.json, models/rf_model.pkl, models/scaler.pkl,
       models/feature_names.json, models/metrics.json
"""

import json
import shutil
import subprocess
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

from feature_engineering import (
    load_dataset, compute_rul, clip_rul,
    add_rolling_features, get_feature_columns, normalize_features
)

DATA_DIR = Path('../data')
MODEL_DIR = Path('../models')
MODEL_DIR.mkdir(exist_ok=True)
VERSIONS_DIR = MODEL_DIR / 'versions'
VERSIONS_DIR.mkdir(exist_ok=True)
REGISTRY_PATH = VERSIONS_DIR / 'registry.json'

MAX_RUL = 130   # Cap for piece-wise linear RUL
ARTIFACT_FILES = [
    'ensemble_model.pkl', 'rf_model.pkl', 'xgb_model.json',
    'scaler.pkl', 'feature_names.json', 'metrics.json',
]


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=Path(__file__).resolve().parent, capture_output=True,
            text=True, timeout=5, check=True,
        ).stdout.strip()
    except Exception:
        return None


def prepare_training_data():
    print("📂 Loading C-MAPSS FD001...")
    train_df = load_dataset(DATA_DIR / 'train_FD001.txt')

    print("🔢 Computing RUL...")
    train_df = compute_rul(train_df)
    train_df = clip_rul(train_df, MAX_RUL)

    print("📈 Adding rolling features...")
    train_df = add_rolling_features(train_df, windows=[5, 10])

    feature_cols = get_feature_columns(train_df)
    print(f"✅ Feature count: {len(feature_cols)}")

    # Normalize
    train_df, scaler = normalize_features(train_df, feature_cols)

    X = train_df[feature_cols].values
    y = train_df['RUL'].values
    groups = train_df['unit_id'].values

    return X, y, groups, feature_cols, scaler


def train_models(X_train, y_train):
    print("\n🌲 Training Random Forest...")
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X_train, y_train)

    print("⚡ Training XGBoost...")
    xgb = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    xgb.fit(X_train, y_train,
            eval_set=[(X_train, y_train)],
            verbose=False)

    # Ensemble: weighted average (XGB slightly better on C-MAPSS)
    ensemble = VotingRegressor(
        estimators=[('rf', rf), ('xgb', xgb)],
        weights=[0.4, 0.6]
    )
    ensemble.fit(X_train, y_train)

    return rf, xgb, ensemble


def evaluate(model, X_test, y_test, name="Model"):
    preds = model.predict(X_test)
    preds = np.clip(preds, 0, MAX_RUL)  # RUL can't be negative

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print(f"\n📊 {name} Metrics:")
    print(f"   MAE:  {mae:.2f}")
    print(f"   RMSE: {rmse:.2f}")
    print(f"   R²:   {r2:.4f}")
    return {'mae': round(mae, 4), 'rmse': round(rmse, 4), 'r2': round(r2, 4)}


def save_artifacts(ensemble, rf, xgb, scaler, feature_cols, metrics):
    print("\n💾 Saving model artifacts...")

    # Save ensemble (this is the primary model used in production)
    joblib.dump(ensemble, MODEL_DIR / 'ensemble_model.pkl')

    # Save individual models too (for diagnostics)
    joblib.dump(rf, MODEL_DIR / 'rf_model.pkl')
    xgb.save_model(str(MODEL_DIR / 'xgb_model.json'))

    # Save scaler (CRITICAL: same scaler must be used at inference)
    joblib.dump(scaler, MODEL_DIR / 'scaler.pkl')

    # Save feature names (used to validate incoming requests)
    with open(MODEL_DIR / 'feature_names.json', 'w') as f:
        json.dump(feature_cols, f)

    # Save metrics
    with open(MODEL_DIR / 'metrics.json', 'w') as f:
        json.dump(metrics, f)

    print(f"✅ Saved to {MODEL_DIR}/")
    print(f"   Feature count: {len(feature_cols)}")

    version_id = archive_version(metrics, feature_cols)
    print(f"🗂️  Archived as version {version_id} (see models/versions/registry.json)")


def archive_version(metrics: dict, feature_cols: list) -> str:
    """
    Copy the just-saved artifacts into models/versions/<id>/ and append a
    registry entry, so a previous model can be restored with restore.py
    instead of every training run silently overwriting the only copy.
    """
    version_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    version_dir = VERSIONS_DIR / version_id
    version_dir.mkdir(exist_ok=True)

    for filename in ARTIFACT_FILES:
        src = MODEL_DIR / filename
        if src.exists():
            shutil.copy2(src, version_dir / filename)

    registry = []
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH, 'r') as f:
            registry = json.load(f)

    registry.append({
        'version': version_id,
        'createdAt': datetime.now(timezone.utc).isoformat(),
        'gitCommit': _git_commit(),
        'featureCount': len(feature_cols),
        'metrics': metrics,
    })

    with open(REGISTRY_PATH, 'w') as f:
        json.dump(registry, f, indent=2)

    return version_id


if __name__ == '__main__':
    X, y, groups, feature_cols, scaler = prepare_training_data()

    # Rolling-window features make consecutive cycles from the same engine
    # highly correlated. A plain row-level train_test_split lets rows from the
    # same unit_id land on both sides, so the model partially memorizes that
    # engine's trajectory - inflating held-out R²/MAE. GroupShuffleSplit keeps
    # every row for a given engine entirely in train or entirely in test.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    train_units = set(groups[train_idx])
    test_units = set(groups[test_idx])
    assert train_units.isdisjoint(test_units), "Engine leaked across train/test split"
    print(f"👥 Grouped split: {len(train_units)} engines train / {len(test_units)} engines test")

    rf, xgb, ensemble = train_models(X_train, y_train)

    print("\n--- EVALUATION ---")
    rf_metrics = evaluate(rf, X_test, y_test, "Random Forest")
    xgb_metrics = evaluate(xgb, X_test, y_test, "XGBoost")
    ens_metrics = evaluate(ensemble, X_test, y_test, "Ensemble (RF+XGB)")

    save_artifacts(ensemble, rf, xgb, scaler, feature_cols, ens_metrics)
    print("\n🎉 Training complete!")