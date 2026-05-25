# syntax=docker/dockerfile:1
# Fast-build image: deps cached separately; models loaded at runtime (not in build).
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PROJECT_ROOT=/app \
    PYTHONPATH=/app \
    FLAGS_use_mkldnn=0 \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

WORKDIR ${PROJECT_ROOT}

# System deps (single layer)
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (best layer cache — rebuilds only when requirements change)
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r requirements.txt

# Application code (small layers)
COPY app/ ./app/
COPY experiments/ ./experiments/
COPY scripts/ ./scripts/
COPY data/annotations/ ./data/annotations/
COPY data/samples/.gitkeep ./data/samples/
COPY data/outputs/.gitkeep ./data/outputs/
COPY .env.example .env
COPY pytest.ini .

RUN chmod +x scripts/*.sh && \
    mkdir -p mlflow_tracking data/outputs data/samples

ENV MLFLOW_TRACKING_URI=http://mlflow:5000 \
    LAYOUT_DEVICE=cpu \
    OCR_USE_GPU=false \
    MAX_UPLOAD_SIZE_MB=10 \
    ALLOWED_EXTENSIONS=.pdf \
    LOG_LEVEL=INFO

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=5 \
    CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
