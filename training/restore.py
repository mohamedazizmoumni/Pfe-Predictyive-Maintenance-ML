"""
Roll back the active model (models/*.pkl etc.) to a previously archived
version. Versions are created automatically by train.py on every run - see
models/versions/registry.json for the list.

Usage:
    python restore.py                  # list available versions
    python restore.py 20260728T171900Z # restore that version as active
"""

import json
import shutil
import sys
from pathlib import Path

MODEL_DIR = Path('../models')
VERSIONS_DIR = MODEL_DIR / 'versions'
REGISTRY_PATH = VERSIONS_DIR / 'registry.json'

ARTIFACT_FILES = [
    'ensemble_model.pkl', 'rf_model.pkl', 'xgb_model.json',
    'scaler.pkl', 'feature_names.json', 'metrics.json',
]


def list_versions() -> list:
    if not REGISTRY_PATH.exists():
        return []
    with open(REGISTRY_PATH, 'r') as f:
        return json.load(f)


def print_versions(registry: list) -> None:
    if not registry:
        print("No archived versions yet - run train.py first.")
        return
    print(f"{'version':<20} {'createdAt':<26} {'commit':<10} {'mae':>8} {'r2':>7}")
    for entry in registry:
        metrics = entry.get('metrics', {})
        print(
            f"{entry['version']:<20} {entry.get('createdAt', ''):<26} "
            f"{(entry.get('gitCommit') or '-'):<10} "
            f"{metrics.get('mae', float('nan')):>8.2f} {metrics.get('r2', float('nan')):>7.4f}"
        )


def restore(version_id: str) -> None:
    version_dir = VERSIONS_DIR / version_id
    if not version_dir.exists():
        print(f"No such version: {version_id}")
        sys.exit(1)

    for filename in ARTIFACT_FILES:
        src = version_dir / filename
        if src.exists():
            shutil.copy2(src, MODEL_DIR / filename)

    print(f"✅ Restored version {version_id} as the active model in {MODEL_DIR}/")
    print("   Restart the ML service for it to pick up the restored files.")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print_versions(list_versions())
    else:
        restore(sys.argv[1])
