"""
Entry-point for the ML service.

Run from the ml_service/ root with the venv python:

    .venv\Scripts\python.exe run.py

The script adds app/ to sys.path so all bare imports inside app/ resolve
correctly, then starts uvicorn programmatically — no CWD juggling required.
"""

import sys
import os
from pathlib import Path

# Make the app/ directory importable without package-prefix
APP_DIR = Path(__file__).resolve().parent / "app"
sys.path.insert(0, str(APP_DIR))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "main_v2:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        app_dir=str(APP_DIR),
    )
