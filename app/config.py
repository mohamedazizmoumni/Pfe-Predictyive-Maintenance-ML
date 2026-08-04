"""Environment-driven configuration for the ML service.

Defaults match the Spring Boot backend's local dev setup
(api-module/src/main/resources/application.yml) so the service works
against the local `pfe` Postgres database out of the box.
"""

from __future__ import annotations

import os


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_PORT = _int("DB_PORT", 5432)
DB_NAME = os.environ.get("DB_NAME", "pfe")
DB_USER = os.environ.get("DB_USER", "postgres")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "admin")

JAVA_BACKEND_URL = os.environ.get("JAVA_BACKEND_URL", "http://localhost:8080")
ML_INTERNAL_API_KEY = os.environ.get("ML_INTERNAL_API_KEY", "sentinel-dev-secret")

# Browser-facing origins allowed to call this service directly (face login,
# ws-nlp socket). Matches the Angular dev origins in the Spring Boot backend's
# cors.allowed-origins. Comma-separated; override via env for other deployments.
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:4200,http://127.0.0.1:4200,http://localhost:3000",
    ).split(",")
    if origin.strip()
]

INVENTORY_CHECK_INTERVAL_MINUTES = _int("INVENTORY_CHECK_INTERVAL_MINUTES", 60)
INVENTORY_REORDER_LEAD_TIME_DAYS = _int("INVENTORY_REORDER_LEAD_TIME_DAYS", 5)
INVENTORY_FORECAST_HORIZON_DAYS = _int("INVENTORY_FORECAST_HORIZON_DAYS", 30)
INVENTORY_USAGE_LOOKBACK_DAYS = _int("INVENTORY_USAGE_LOOKBACK_DAYS", 90)
INVENTORY_NOTIFY_COOLDOWN_HOURS = _int("INVENTORY_NOTIFY_COOLDOWN_HOURS", 24)
