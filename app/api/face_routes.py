"""FastAPI routes for face recognition and enrollment."""

from __future__ import annotations

import logging
from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from face_recognition_utils import FaceRecognitionUtils
from face_store import FaceStore
from schemas import FaceEnrollResponse, FaceRecognizeResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/face", tags=["face"])

# Singleton face store shared across all requests
face_store = FaceStore()


@router.post("/enroll", response_model=FaceEnrollResponse)
async def enroll_face(
    user_id: int = Query(..., description="User ID from the database"),
    image: UploadFile = File(..., description="Face image file"),
) -> FaceEnrollResponse:
    """
    Enroll (or add) a face embedding for a user.
    Calling this endpoint multiple times appends a new embedding rather than
    replacing the existing one. The signup image and a profile-picture upload
    each contribute one embedding; recognition succeeds if the live frame
    matches ANY of them.
    """
    try:
        image_bytes = await image.read()
        image_array = FaceRecognitionUtils.load_image_from_bytes(image_bytes)
        if image_array is None:
            raise HTTPException(status_code=400, detail="Invalid image format")

        num_faces = FaceRecognitionUtils.detect_faces(image_array)
        if num_faces == 0:
            raise HTTPException(status_code=400, detail="No face detected in the image")
        if num_faces > 1:
            logger.warning(f"Multiple faces detected ({num_faces}) for user {user_id}. Using first.")

        encoding = FaceRecognitionUtils.extract_face_encoding(image_array)
        if encoding is None:
            raise HTTPException(status_code=400, detail="Failed to extract face encoding")

        user_id_str = str(user_id)
        face_store.enroll_user(user_id_str, encoding)
        encoding_count = len(face_store.get_user_encodings(user_id_str))
        logger.info(f"Face enrolled for user {user_id}. Total stored embeddings: {encoding_count}")

        return FaceEnrollResponse(status="enrolled", user_id=user_id_str, encoding_count=encoding_count)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Face enrollment failed for user {user_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Face enrollment failed: {str(e)}")


@router.post("/recognize", response_model=FaceRecognizeResponse)
async def recognize_face(
    image: UploadFile = File(..., description="Face image file to identify"),
) -> FaceRecognizeResponse:
    """
    Identify a face against all enrolled embeddings.
    The frame is compared against EVERY stored embedding for EVERY user.
    If a user has two embeddings (signup + profile photo) the frame needs to
    match only the closer one. The user whose best embedding is closest and
    whose distance is below DISTANCE_THRESHOLD is returned.
    """
    try:
        image_bytes = await image.read()
        image_array = FaceRecognitionUtils.load_image_from_bytes(image_bytes)
        if image_array is None:
            raise HTTPException(status_code=400, detail="Invalid image format")

        num_faces = FaceRecognitionUtils.detect_faces(image_array)
        if num_faces == 0:
            raise HTTPException(status_code=400, detail="No face detected in the image")

        test_encoding = FaceRecognitionUtils.extract_face_encoding(image_array)
        if test_encoding is None:
            raise HTTPException(status_code=400, detail="Failed to extract face encoding")

        all_users = face_store.get_all_users()
        known_encodings = [
            (user_id, embedding)
            for user_id, embeddings in all_users.items()
            for embedding in embeddings
        ]

        if not known_encodings:
            raise HTTPException(status_code=401, detail="No enrolled faces found")

        best_user_id, best_distance = FaceRecognitionUtils.find_best_match(test_encoding, known_encodings)

        if best_user_id is None or not FaceRecognitionUtils.is_match(best_distance):
            logger.warning(f"Recognition failed - best distance {best_distance:.4f} exceeds threshold {FaceRecognitionUtils.DISTANCE_THRESHOLD}")
            raise HTTPException(status_code=401, detail="No matching face found")

        confidence = FaceRecognitionUtils.distance_to_confidence(best_distance)

        if confidence < FaceRecognitionUtils.MIN_CONFIDENCE_THRESHOLD:
            logger.warning(f"Recognition rejected - confidence {confidence:.1f}% below minimum {FaceRecognitionUtils.MIN_CONFIDENCE_THRESHOLD}%")
            raise HTTPException(status_code=401, detail="No matching face found")

        logger.info(f"Face recognised: user={best_user_id}  distance={best_distance:.4f}  confidence={confidence:.1f}%")
        return FaceRecognizeResponse(user_id=best_user_id, confidence=confidence)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Face recognition failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Face recognition failed: {str(e)}")


@router.get("/stats")
async def get_face_stats():
    """Return face-store statistics."""
    return {"status": "ok", **face_store.get_stats()}


@router.delete("/enroll")
async def delete_enrollment(
    user_id: int = Query(..., description="User ID whose embeddings should be removed"),
):
    """
    Admin endpoint — remove all stored embeddings for a user.
    Called when an administrator resets a user's face enrollment.
    """
    user_id_str = str(user_id)
    if face_store.user_exists(user_id_str):
        face_store.delete_user(user_id_str)
        logger.info(f"Deleted all face embeddings for user {user_id}")
        return {"message": f"Enrollment deleted for user {user_id}", "user_id": user_id_str}
    else:
        raise HTTPException(status_code=404, detail=f"No enrollment found for user {user_id}")
