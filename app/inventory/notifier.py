"""Calls the Java backend to notify the Stock Manager of a shortage prediction.

The ML service never emails or creates records directly — it only informs
the backend, which owns the STOCK_MANAGER email/notification delivery.
"""

from __future__ import annotations

import logging

import httpx

import config
from inventory.schemas import ShortageForecast

logger = logging.getLogger(__name__)


def notify_java_backend(forecast: ShortageForecast) -> bool:
    url = f"{config.JAVA_BACKEND_URL}/api/v1/inventory/parts/{forecast.part_id}/shortage-forecast"
    payload = {
        "recommendedQuantity": forecast.recommended_quantity,
        "reason": forecast.reason,
        "confidence": forecast.confidence,
        "predictedStockoutDate": (
            forecast.predicted_stockout_date.isoformat() if forecast.predicted_stockout_date else None
        ),
    }
    headers = {"X-Internal-Key": config.ML_INTERNAL_API_KEY}

    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=10.0)
        response.raise_for_status()
        logger.info("Notified backend of shortage for part %s (id=%s)", forecast.part_name, forecast.part_id)
        return True
    except httpx.HTTPError as e:
        logger.error("Failed to notify backend for part %s (id=%s): %s", forecast.part_name, forecast.part_id, e)
        return False
