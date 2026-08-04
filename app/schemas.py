from pydantic import BaseModel


# Face recognition schemas, used by the live v2 service (api/face_routes.py).
# The RUL prediction schemas that used to live here belonged to the dead v1
# API (app/main.py, app/predictor.py) and were removed with it — see
# schemas_v2.py for the live prediction contract.

class FaceEnrollResponse(BaseModel):
    """Response from face enrollment endpoint."""
    status: str = "enrolled"
    user_id: str
    encoding_count: int


class FaceRecognizeResponse(BaseModel):
    """Response from face recognition endpoint."""
    user_id: str
    confidence: float  # 0-100 confidence score