"""FastAPI routes for NLP maintenance analysis."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from nlp.schemas import NLPAnalyzeRequest, NLPAnalyzeResponse, NLPHealthResponse, NLPTrainRequest, NLPTrainResponse
from services.nlp_service import nlp_service


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/nlp", tags=["nlp"])


@router.post("/analyze", response_model=NLPAnalyzeResponse)
async def analyze_text(payload: NLPAnalyzeRequest) -> NLPAnalyzeResponse:
    try:
        return await nlp_service.analyze_async(payload)
    except Exception as exc:
        logger.exception("NLP analysis failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/train", response_model=NLPTrainResponse)
async def train_model(payload: NLPTrainRequest) -> NLPTrainResponse:
    try:
        return await nlp_service.train_async(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("NLP training failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/health", response_model=NLPHealthResponse)
async def health() -> NLPHealthResponse:
    return nlp_service.health()
