"""FastAPI routes for inventory shortage detection."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from inventory.schemas import InventoryCheckResult
from inventory.service import inventory_shortage_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/inventory", tags=["inventory"])


@router.post("/check", response_model=InventoryCheckResult)
async def check_inventory() -> InventoryCheckResult:
    """
    Run an on-demand inventory shortage check.
    Analyzes current stock and usage history for every part and notifies
    the Stock Manager (via the Java backend) of any part that is already
    low/out of stock or predicted to run out before a reorder could arrive.
    """
    try:
        return inventory_shortage_service.run_check()
    except Exception as e:
        logger.error(f"Inventory check failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inventory check failed: {str(e)}")


@router.get("/status")
async def inventory_status():
    """Return the summary of the most recent inventory check, if any has run."""
    if inventory_shortage_service.last_result is None:
        return {"status": "no_check_run_yet"}
    return {"status": "ok", "last_result": inventory_shortage_service.last_result}
