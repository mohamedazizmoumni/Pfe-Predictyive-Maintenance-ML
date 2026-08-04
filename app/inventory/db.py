"""Read-only Postgres access for inventory shortage detection.

Only SELECT statements are issued here — the ML service must never write
to the `parts`/`inventory_usage` tables owned by the Java backend.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from typing import List

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

import config

logger = logging.getLogger(__name__)

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        url = (
            f"postgresql+psycopg2://{config.DB_USER}:{config.DB_PASSWORD}"
            f"@{config.DB_HOST}:{config.DB_PORT}/{config.DB_NAME}"
        )
        _engine = create_engine(url, pool_pre_ping=True)
    return _engine


@dataclass
class PartRow:
    id: int
    part_number: str
    name: str
    current_stock: int
    minimum_stock: int
    reorder_quantity: int | None


@dataclass
class UsageRow:
    quantity_used: int
    used_date: datetime


def fetch_all_parts() -> List[PartRow]:
    query = text(
        """
        SELECT id, part_number, name, current_stock, minimum_stock, reorder_quantity
        FROM parts
        """
    )
    with get_engine().connect() as conn:
        rows = conn.execute(query).mappings().all()
    return [
        PartRow(
            id=row["id"],
            part_number=row["part_number"],
            name=row["name"],
            current_stock=row["current_stock"],
            minimum_stock=row["minimum_stock"],
            reorder_quantity=row["reorder_quantity"],
        )
        for row in rows
    ]


def fetch_usage_history(part_id: int, since_date: date) -> List[UsageRow]:
    query = text(
        """
        SELECT quantity_used, used_date
        FROM inventory_usage
        WHERE part_id = :part_id AND used_date >= :since_date
        ORDER BY used_date ASC
        """
    )
    with get_engine().connect() as conn:
        rows = conn.execute(query, {"part_id": part_id, "since_date": since_date}).mappings().all()
    return [UsageRow(quantity_used=row["quantity_used"], used_date=row["used_date"]) for row in rows]
