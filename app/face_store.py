"""
Face Embedding Storage
Handles loading, saving, and managing face embeddings in persistent local storage.

Storage format: JSON (not pickle) so it is NOT matched by the *.pkl gitignore rule.
Storage location: <project-root>/face_data/face_embeddings.json
  - Anchored to the project root via this file's path, so it is the same file
    regardless of which directory the process is launched from.
  - The face_data/ directory is git-tracked (contains a .gitkeep) so the folder
    survives clones; the embeddings file itself is NOT gitignored.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List
import numpy as np

logger = logging.getLogger(__name__)

# Project root = two levels up from app/face_store.py  (ml_service/)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_FACE_DATA_DIR = _PROJECT_ROOT / "face_data"
FACE_EMBEDDINGS_FILE = str(_FACE_DATA_DIR / "face_embeddings.json")


class FaceStore:
    """Manages face embedding storage and retrieval using a JSON file."""

    def __init__(self, storage_path: str = FACE_EMBEDDINGS_FILE):
        """
        Initialise FaceStore.

        Args:
            storage_path: Absolute path to the JSON storage file.
                          Defaults to <project-root>/face_data/face_embeddings.json.
        """
        self.storage_path = Path(storage_path)
        self.embeddings: Dict[str, List[np.ndarray]] = {}
        self._ensure_dir()
        self._load()
        logger.info("FaceStore initialised. Storage: %s", self.storage_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_dir(self) -> None:
        """Create the storage directory (and .gitkeep) if they don't exist."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        gitkeep = self.storage_path.parent / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()

    def _load(self) -> None:
        """Load embeddings from the JSON file on disk."""
        if not self.storage_path.exists():
            logger.info("No face embeddings file found at %s — starting fresh.", self.storage_path)
            self.embeddings = {}
            return

        try:
            with open(self.storage_path, "r", encoding="utf-8") as fh:
                raw: Dict[str, List[List[float]]] = json.load(fh)

            # Convert JSON lists back to numpy arrays
            self.embeddings = {
                uid: [np.array(enc, dtype=np.float64) for enc in encodings]
                for uid, encodings in raw.items()
            }
            logger.info(
                "Loaded %d user(s) (%d encoding(s)) from %s",
                len(self.embeddings),
                sum(len(v) for v in self.embeddings.values()),
                self.storage_path,
            )
        except Exception as exc:
            logger.error("Failed to load face embeddings from %s: %s", self.storage_path, exc)
            self.embeddings = {}

    def _save(self) -> None:
        """Persist embeddings to the JSON file."""
        try:
            # Convert numpy arrays to plain Python lists for JSON serialisation
            serialisable = {
                uid: [enc.tolist() for enc in encodings]
                for uid, encodings in self.embeddings.items()
            }
            with open(self.storage_path, "w", encoding="utf-8") as fh:
                json.dump(serialisable, fh)
            logger.info(
                "Saved %d user(s) to %s",
                len(self.embeddings),
                self.storage_path,
            )
        except Exception as exc:
            logger.error("Failed to save face embeddings: %s", exc)
            raise

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enroll_user(self, user_id: str, encoding: np.ndarray) -> None:
        """
        Add a face encoding for a user.

        Repeated calls APPEND — existing embeddings are never overwritten, so
        a signup embedding and a later profile-picture embedding both stay
        active. Recognition succeeds if the live frame matches ANY of them.
        """
        user_id = str(user_id)
        if user_id not in self.embeddings:
            self.embeddings[user_id] = []
        self.embeddings[user_id].append(encoding)
        self._save()
        logger.info(
            "Enrolled face for user %s. Total encodings stored: %d",
            user_id,
            len(self.embeddings[user_id]),
        )

    def get_user_encodings(self, user_id: str) -> List[np.ndarray]:
        """Return all stored encodings for *user_id*, or an empty list."""
        return self.embeddings.get(str(user_id), [])

    def get_all_users(self) -> Dict[str, List[np.ndarray]]:
        """Return a shallow copy of the full embeddings dict."""
        return self.embeddings.copy()

    def user_exists(self, user_id: str) -> bool:
        """True if *user_id* has at least one stored encoding."""
        uid = str(user_id)
        return uid in self.embeddings and len(self.embeddings[uid]) > 0

    def delete_user(self, user_id: str) -> None:
        """Remove all encodings for *user_id* and persist."""
        uid = str(user_id)
        if uid in self.embeddings:
            del self.embeddings[uid]
            self._save()
            logger.info("Deleted all encodings for user %s", uid)

    def replace_user(self, user_id: str, encoding: np.ndarray) -> None:
        """
        Replace ALL existing encodings for *user_id* with a single new one.

        Use this when a profile picture is updated so the new embedding
        replaces the old one rather than accumulating indefinitely.
        """
        uid = str(user_id)
        self.embeddings[uid] = [encoding]
        self._save()
        logger.info("Replaced face encoding for user %s", uid)

    def get_stats(self) -> dict:
        """Return storage statistics."""
        total_users = len(self.embeddings)
        total_encodings = sum(len(v) for v in self.embeddings.values())
        return {
            "total_users": total_users,
            "total_encodings": total_encodings,
            "average_encodings_per_user": (
                round(total_encodings / total_users, 2) if total_users > 0 else 0
            ),
            "storage_path": str(self.storage_path),
        }

    def clear_all(self) -> None:
        """Delete all embeddings (use with caution)."""
        self.embeddings = {}
        self._save()
        logger.warning("Cleared ALL face embeddings from %s", self.storage_path)
