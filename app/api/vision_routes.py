"""Equipment-photo vision analysis endpoints."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from services.vision_service import vision_service
from vision.schemas import VisionAnalyzeResponse, VisionHealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/vision", tags=["vision"])


@router.post("/analyze-equipment", response_model=VisionAnalyzeResponse)
async def analyze_equipment_photo(
    image: UploadFile = File(..., description="Equipment photo to analyze"),
    machineId: Optional[int] = Query(None),
    context: Optional[str] = Query(None, description="Optional free-text context to steer the analysis"),
) -> VisionAnalyzeResponse:
    try:
        image_bytes = await image.read()
        question = None
        if context:
            from services.vision_service import MAINTENANCE_PROMPT
            question = f"{MAINTENANCE_PROMPT}\nAdditional context: {context}"
        return await vision_service.analyze_async(image_bytes, question)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Vision analysis failed for machine {machineId}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Vision analysis failed")


@router.get("/health", response_model=VisionHealthResponse)
async def vision_health() -> VisionHealthResponse:
    return vision_service.health()
