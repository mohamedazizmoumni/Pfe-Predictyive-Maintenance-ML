"""Socket.IO handlers for realtime NLP analysis events."""

from __future__ import annotations

import logging
from typing import Any

from nlp.schemas import NLPAnalyzeRequest
from services.nlp_service import nlp_service


logger = logging.getLogger(__name__)


def _normalize_payload(payload: Any) -> NLPAnalyzeRequest:
    if isinstance(payload, NLPAnalyzeRequest):
        return payload
    if isinstance(payload, str):
        return NLPAnalyzeRequest(text=payload)
    if isinstance(payload, dict):
        if "text" not in payload and "message" in payload:
            payload = {**payload, "text": payload["message"]}
        return NLPAnalyzeRequest.model_validate(payload)
    raise ValueError("unsupported NLP websocket payload")


def register_nlp_socket_handlers(socket_server) -> None:
    """Attach NLP-specific handlers to the Socket.IO server."""

    @socket_server.on("technician_report")
    async def technician_report(sid, payload):
        request = _normalize_payload(payload)
        result = await nlp_service.analyze_async(request)
        result_payload = result.model_dump()
        await socket_server.emit("nlp_analysis", result_payload, room=sid)
        return result_payload

    @socket_server.on("operator_comment")
    async def operator_comment(sid, payload):
        request = _normalize_payload(payload)
        result = await nlp_service.analyze_async(request)
        result_payload = result.model_dump()
        await socket_server.emit("nlp_analysis", result_payload, room=sid)
        return result_payload
