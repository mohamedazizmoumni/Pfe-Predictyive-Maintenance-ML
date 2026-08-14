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
# requirements.txt pins torch==2.13.0 with no index override, so a plain
# `pip install -r requirements.txt` resolves it against the default PyPI
# index, which serves the GPU build - that pulls in the full CUDA/cuDNN/
# nvJitLink/cusparse/etc dependency matrix (multi-GB) even though this
# service never touches a GPU. Same problem already diagnosed and fixed for
# the ML unit-test stage in sentinel-devops/Jenkinsfile.ci-local, but this
# Dockerfile's own install never got the equivalent fix, so `docker build`
# still pulled the GPU wheel here. Split the install: everything except
# torch/transformers/accelerate/einops from the normal index, torch from
# PyTorch's dedicated CPU-only wheel index, then the rest - version specs
# are read out of requirements.txt itself rather than hardcoded here, so a
# version bump there can't silently drift out of sync with this file.
RUN grep -v -E '^(torch|transformers|accelerate|einops)==' requirements.txt > requirements-cpu.txt \
    && pip install --no-cache-dir --user -r requirements-cpu.txt \
    && pip install --no-cache-dir --user "$(grep -E '^torch==' requirements.txt)" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user $(grep -E '^(transformers|accelerate|einops)==' requirements.txt)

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
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=10)"

CMD ["python", "run.py"]
