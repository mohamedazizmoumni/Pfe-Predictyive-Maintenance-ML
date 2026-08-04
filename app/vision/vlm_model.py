"""Local vision-language model wrapper — vikhyatk/moondream2 via transformers.

The standalone `moondream` PyPI client package (as of 1.3.0) now defaults to
a paid cloud API, and its "local" mode (PhotonVL) explicitly requires a CUDA
or Apple MPS GPU and raises if neither is available — neither fits a
CPU-only deployment. This loads the original open-weights model (Apache 2.0)
directly through `transformers` instead, which supports plain CPU inference.
"""

from __future__ import annotations

import logging
from typing import Optional

from PIL import Image

logger = logging.getLogger(__name__)

MODEL_ID = "vikhyatk/moondream2"
MODEL_REVISION = "2025-06-21"


class MoondreamVLM:
    """Never raises from __init__. A missing/undownloaded model or a broken
    torch/transformers install degrades to is_loaded=False (mirrors
    FailureClassifierModel's load-or-degrade pattern in app/nlp/classifier.py)
    so the rest of the service is unaffected either way.
    """

    def __init__(self) -> None:
        self.model = None
        self.is_loaded = False
        self._load()

    def _load(self) -> None:
        try:
            from transformers import AutoModelForCausalLM

            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                trust_remote_code=True,
                device_map={"": "cpu"},
            )
            self.is_loaded = True
            logger.info("Vision model %s@%s loaded (CPU)", MODEL_ID, MODEL_REVISION)
        except Exception as e:
            logger.error("Failed to load vision model %s: %s", MODEL_ID, e, exc_info=True)
            self.model = None
            self.is_loaded = False

    def describe(self, image: Image.Image, question: str) -> str:
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Vision model not loaded")
        result = self.model.query(image, question)
        return result["answer"]
