# ============================================================================
# Domain-Adaptive Embedding Pipeline — Docker Container
# ============================================================================
# Multi-stage build for minimal production image
#
# Build:  docker build -t embedding-pipeline .
# Run:    docker run -p 8000:8000 --env-file .env embedding-pipeline
# Dev:    docker run -p 8501:8501 --env-file .env embedding-pipeline streamlit
# ============================================================================

# ── Stage 1: Base with dependencies ─────────────────────────────────────────
FROM python:3.12-slim AS base

WORKDIR /app

# System dependencies for faiss-cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir uvicorn[standard] fastapi groq

# ── Stage 2: Application ────────────────────────────────────────────────────
FROM base AS app

WORKDIR /app

# Copy source code
COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
COPY api.py .
COPY app.py .

# Copy data and models if they exist (for pre-built images)
COPY data/ data/
COPY models/ models/
COPY results/ results/

# Create required directories
RUN mkdir -p data/raw data/processed data/training data/evaluation \
    models/finetuned results/metrics results/training_logs

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Default: run FastAPI server
EXPOSE 8000 8501

ENTRYPOINT ["sh", "-c"]
CMD ["uvicorn api:app --host 0.0.0.0 --port 8000"]
