"""Pydantic models for the inventory shortage detection feature."""

from __future__ import annotations

from datetime import date
from typing import List, Optional

from pydantic import BaseModel


class ShortageForecast(BaseModel):
    part_id: int
    part_number: str
    part_name: str
    current_stock: int
    minimum_stock: int
    recommended_quantity: int
    predicted_stockout_date: Optional[date] = None
    reason: str
    confidence: float


class InventoryCheckResult(BaseModel):
    checked_parts: int
    flagged: List[ShortageForecast]
    notified_part_ids: List[int]
    ran_at: str
