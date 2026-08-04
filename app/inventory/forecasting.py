"""Per-part shortage forecasting.

Flags a part when it is either already at/below its minimum stock
(reactive) or, based on a demand-trend model fit to its usage history, is
projected to stock out before a reorder placed today could realistically
arrive (predictive). Uses scikit-learn's LinearRegression on cumulative
usage vs. day-offset — robust to the sparse, noisy per-part usage records
found in `inventory_usage` without requiring a dedicated forecasting
dependency.
"""

from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from typing import List, Optional

import numpy as np
from sklearn.linear_model import LinearRegression

import config
from inventory.db import PartRow, UsageRow
from inventory.schemas import ShortageForecast

logger = logging.getLogger(__name__)


def _estimate_daily_rate(usage_rows: List[UsageRow], first_date: date, today: date) -> float:
    if len(usage_rows) >= 2:
        day_offsets = np.array(
            [(row.used_date.date() - first_date).days for row in usage_rows]
        ).reshape(-1, 1)
        cumulative = np.cumsum([row.quantity_used for row in usage_rows])
        model = LinearRegression()
        model.fit(day_offsets, cumulative)
        return max(float(model.coef_[0]), 0.0)

    if len(usage_rows) == 1:
        total_used = usage_rows[0].quantity_used
        days_span = max((today - first_date).days, 1)
        return total_used / days_span

    return 0.0


def forecast_part(part: PartRow, usage_rows: List[UsageRow], today: date) -> Optional[ShortageForecast]:
    lead_time_days = config.INVENTORY_REORDER_LEAD_TIME_DAYS
    horizon_days = config.INVENTORY_FORECAST_HORIZON_DAYS
    lookback_days = config.INVENTORY_USAGE_LOOKBACK_DAYS

    first_date = usage_rows[0].used_date.date() if usage_rows else today
    predicted_daily_rate = _estimate_daily_rate(usage_rows, first_date, today)

    days_until_stockout = (
        part.current_stock / predicted_daily_rate if predicted_daily_rate > 0 else None
    )

    reactive_breach = part.current_stock <= part.minimum_stock
    predictive_breach = days_until_stockout is not None and days_until_stockout <= lead_time_days

    if not (reactive_breach or predictive_breach):
        return None

    reason_parts = []
    if reactive_breach:
        reason_parts.append(
            f"Current stock ({part.current_stock}) is already at or below the configured "
            f"minimum threshold ({part.minimum_stock})."
        )
    if predictive_breach:
        reason_parts.append(
            f"Usage-trend analysis (linear regression over {len(usage_rows)} usage record(s) "
            f"in the last {lookback_days} days) estimates a consumption rate of "
            f"{predicted_daily_rate:.2f} units/day. At this rate, current stock will be depleted "
            f"in approximately {days_until_stockout:.1f} day(s) — at or before the configured "
            f"reorder lead time of {lead_time_days} day(s), meaning a new order would not arrive in time."
        )
    if not usage_rows:
        reason_parts.append(
            "No usage history was found for this part; the recommendation is based solely on "
            "current stock versus the minimum stock threshold."
        )
    reason = " ".join(reason_parts)

    demand_qty = math.ceil(predicted_daily_rate * (lead_time_days + horizon_days)) if predicted_daily_rate > 0 else 0
    deficit = max(part.minimum_stock - part.current_stock, 0)
    recommended_quantity = max(part.reorder_quantity or 0, demand_qty + deficit, 1)

    predicted_stockout_date = (
        today + timedelta(days=round(days_until_stockout)) if days_until_stockout is not None else None
    )

    confidence = min(1.0, len(usage_rows) / 30)

    return ShortageForecast(
        part_id=part.id,
        part_number=part.part_number,
        part_name=part.name,
        current_stock=part.current_stock,
        minimum_stock=part.minimum_stock,
        recommended_quantity=recommended_quantity,
        predicted_stockout_date=predicted_stockout_date,
        reason=reason,
        confidence=round(confidence, 2),
    )
