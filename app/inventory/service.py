"""Orchestrates the inventory shortage check: fetch parts, forecast, notify."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Dict

import config
from inventory.db import fetch_all_parts, fetch_usage_history
from inventory.forecasting import forecast_part
from inventory.notifier import notify_java_backend
from inventory.schemas import InventoryCheckResult

logger = logging.getLogger(__name__)


class InventoryShortageService:
    def __init__(self) -> None:
        self._last_notified_at: Dict[int, datetime] = {}
        self.last_result: InventoryCheckResult | None = None

    def _should_notify(self, part_id: int, now: datetime) -> bool:
        last = self._last_notified_at.get(part_id)
        if last is None:
            return True
        cooldown = timedelta(hours=config.INVENTORY_NOTIFY_COOLDOWN_HOURS)
        return now - last >= cooldown

    def run_check(self) -> InventoryCheckResult:
        now = datetime.now()
        today = date.today()
        since_date = today - timedelta(days=config.INVENTORY_USAGE_LOOKBACK_DAYS)

        parts = fetch_all_parts()
        flagged = []
        notified_ids = []

        for part in parts:
            usage_rows = fetch_usage_history(part.id, since_date)
            forecast = forecast_part(part, usage_rows, today)
            if forecast is None:
                continue

            flagged.append(forecast)

            if not self._should_notify(part.id, now):
                logger.info("Skipping notification for part %s (id=%s): within cooldown", part.name, part.id)
                continue

            if notify_java_backend(forecast):
                self._last_notified_at[part.id] = now
                notified_ids.append(part.id)

        result = InventoryCheckResult(
            checked_parts=len(parts),
            flagged=flagged,
            notified_part_ids=notified_ids,
            ran_at=now.isoformat(),
        )
        self.last_result = result
        logger.info(
            "Inventory check complete: checked=%d flagged=%d notified=%d",
            len(parts), len(flagged), len(notified_ids),
        )
        return result


inventory_shortage_service = InventoryShortageService()
