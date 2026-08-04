"""Bytes -> PIL image decoding for uploaded equipment photos.

Mirrors FaceRecognitionUtils.load_image_from_bytes (app/face_recognition_utils.py) —
same decode-or-None-on-failure shape, just returning a PIL Image instead of an
ndarray since that's what the vision model consumes directly.
"""

from __future__ import annotations

import io
import logging
from typing import Optional

from PIL import Image

logger = logging.getLogger(__name__)


class VisionImageUtils:

    @staticmethod
    def load_pil_image_from_bytes(image_bytes: bytes) -> Optional[Image.Image]:
        try:
            image = Image.open(io.BytesIO(image_bytes))
            if image.mode != "RGB":
                image = image.convert("RGB")
            return image
        except Exception as e:
            logger.error(f"Failed to decode uploaded equipment photo: {e}")
            return None
