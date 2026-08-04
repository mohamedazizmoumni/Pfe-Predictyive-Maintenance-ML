"""
Face Recognition Utilities
Handles face detection, encoding extraction, and comparison.
"""

import logging
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
import io
import base64
import face_recognition

logger = logging.getLogger(__name__)


class FaceRecognitionUtils:
    """Utilities for face detection and encoding."""

    # Distance threshold for face matching (lower = stricter).
    # face_recognition uses dlib 128-D embeddings where a distance of 0.6 is
    # the library's recommended default but is often too permissive for
    # production.  0.50 gives a better false-positive rate while keeping
    # false-negatives low for typical webcam quality.
    DISTANCE_THRESHOLD = 0.50

    # Minimum confidence (0-100) required to accept a match.
    # With DISTANCE_THRESHOLD = 0.50 a distance of 0.50 maps to 0 % confidence,
    # so any accepted match will have confidence > 0.  Raise this value if you
    # want to enforce a floor (e.g. 40 means "accept only if > 40 % confident").
    MIN_CONFIDENCE_THRESHOLD = 40.0

    @staticmethod
    def load_image_from_bytes(image_bytes: bytes) -> Optional[np.ndarray]:
        """
        Load image from raw bytes.

        Args:
            image_bytes: Raw image bytes

        Returns:
            Image array or None if loading fails
        """
        try:
            image = Image.open(io.BytesIO(image_bytes))
            # Convert to RGB if needed (handles RGBA, L, P, etc.)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            return np.array(image)
        except Exception as e:
            logger.error(f"Failed to load image from bytes: {e}")
            return None

    @staticmethod
    def load_image_from_base64(image_base64: str) -> Optional[np.ndarray]:
        """
        Load image from base64 string.

        Args:
            image_base64: Base64 encoded image string

        Returns:
            Image array or None if loading fails
        """
        try:
            image_bytes = base64.b64decode(image_base64)
            return FaceRecognitionUtils.load_image_from_bytes(image_bytes)
        except Exception as e:
            logger.error(f"Failed to load image from base64: {e}")
            return None

    @staticmethod
    def detect_faces(image: np.ndarray) -> int:
        """
        Detect number of faces in image.

        Args:
            image: Image array (RGB)

        Returns:
            Number of faces detected
        """
        try:
            face_locations = face_recognition.face_locations(image)
            return len(face_locations)
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            return 0

    @staticmethod
    def extract_face_encoding(image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract face encoding from image.

        Args:
            image: Image array (RGB)

        Returns:
            Face encoding array (128-dimensional) or None if no face found
        """
        try:
            face_locations = face_recognition.face_locations(image)

            if not face_locations:
                logger.warning("No face detected in image")
                return None

            if len(face_locations) > 1:
                logger.warning(f"Multiple faces detected ({len(face_locations)}). Using first face.")

            encodings = face_recognition.face_encodings(image, face_locations)

            if not encodings:
                logger.error("Failed to extract face encoding")
                return None

            return encodings[0]

        except Exception as e:
            logger.error(f"Face encoding extraction failed: {e}")
            return None

    @staticmethod
    def compare_encodings(encoding1: np.ndarray,
                          encoding2: np.ndarray) -> float:
        """
        Compare two face encodings using Euclidean distance.

        Args:
            encoding1: First face encoding (128-dimensional)
            encoding2: Second face encoding (128-dimensional)

        Returns:
            Distance between encodings (lower = more similar)
        """
        try:
            distance = float(np.linalg.norm(encoding1 - encoding2))
            return distance
        except Exception as e:
            logger.error(f"Encoding comparison failed: {e}")
            return float('inf')

    @staticmethod
    def find_best_match(
        test_encoding: np.ndarray,
        known_encodings: List[Tuple[str, np.ndarray]],
    ) -> Tuple[Optional[str], float]:
        """
        Find best match for test_encoding across ALL stored embeddings of ALL users.

        Each element of known_encodings is a (user_id, embedding) pair so that
        the same user can appear multiple times (signup embedding + profile-photo
        embedding).  The pair with the smallest distance wins.

        Args:
            test_encoding: Face encoding to identify
            known_encodings: List of (user_id, embedding) tuples

        Returns:
            (best_user_id, best_distance) – user_id is None if list is empty
        """
        if not known_encodings:
            return None, float('inf')

        best_user_id: Optional[str] = None
        best_distance: float = float('inf')

        for user_id, embedding in known_encodings:
            distance = FaceRecognitionUtils.compare_encodings(test_encoding, embedding)
            if distance < best_distance:
                best_distance = distance
                best_user_id = user_id

        return best_user_id, best_distance

    @staticmethod
    def is_match(distance: float,
                 threshold: float = DISTANCE_THRESHOLD) -> bool:
        """
        Check if distance indicates a match.

        Args:
            distance: Euclidean distance between encodings
            threshold: Distance threshold (lower = stricter)

        Returns:
            True if distance is strictly below threshold
        """
        return distance < threshold

    @staticmethod
    def distance_to_confidence(
        distance: float,
        threshold: float = DISTANCE_THRESHOLD,
    ) -> float:
        """
        Convert Euclidean distance to a 0-100 confidence score.

        The mapping is linear:
          distance = 0        → confidence = 100
          distance = threshold → confidence = 0
          distance > threshold → confidence < 0 (clamped to 0)

        Args:
            distance: Euclidean distance
            threshold: The acceptance threshold used for the same comparison

        Returns:
            Confidence score in [0, 100]
        """
        if distance <= 0:
            return 100.0
        if distance >= threshold:
            return 0.0
        confidence = (1.0 - (distance / threshold)) * 100.0
        return round(max(0.0, min(100.0, confidence)), 2)
