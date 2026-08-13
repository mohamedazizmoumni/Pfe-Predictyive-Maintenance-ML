# Predictive Maintenance ML Service
# Multi-stage build. Build context is the ml_service/ root (see docker-compose.yml).
#
# The app's modules resolve model/data paths relative to the project root
# (e.g. predictor_v2.py: Path(__file__).resolve().parents[1] / "models"), so
# run.py, app/, models/, data/, and face_data/ must all sit as siblings here -
# same layout as local dev, not flattened into a single directory.

FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    cmake \
    make \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

FROM python:3.11-slim

WORKDIR /app

COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

COPY run.py .
COPY app/ ./app/
COPY models/ ./models/
COPY data/ ./data/
COPY face_data/ ./face_data/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

CMD ["python", "run.py"]
