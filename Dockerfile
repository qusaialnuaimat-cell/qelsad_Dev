# =============================================================================
# QlSAD — Production Dockerfile
# =============================================================================
# Multi-stage build: builder → runtime-base → api | celery | beat | frontend
#
# KEY FIX: venv is created at /venv in the builder stage so the shebang paths
# (#!/venv/bin/python) are identical in both builder and runtime containers.
# Previously it was built at /build/venv and copied to /venv — shebangs pointed
# to a path that didn't exist, causing "No such file or directory" on every exec.
# =============================================================================

# ---------------------------------------------------------------------------
# Stage 1 — Dependency builder
# ---------------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .

# Create venv at /venv — MUST match the runtime path so shebangs are valid
RUN python -m venv /venv && \
    /venv/bin/pip install --upgrade pip && \
    /venv/bin/pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 — Runtime base (shared by all application targets)
# ---------------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS runtime-base

# libgl1 is the correct Debian Bookworm package name (not libgl1-mesa-glx)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    libffi8 \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    tesseract-ocr-eng \
    redis-tools \
    curl \
    tini \
    && rm -rf /var/lib/apt/lists/*

# Copy venv from builder — path /venv matches shebang #!/venv/bin/python
COPY --from=builder /venv /venv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    # Put /venv/bin first so celery, alembic, uvicorn etc. resolve correctly
    PATH="/venv/bin:$PATH" \
    APP_ENV=production \
    LOG_FORMAT=json \
    LOG_LEVEL=INFO

# Create non-root user BEFORE chown so we don't run as root
RUN groupadd --gid 1001 qlsad && \
    useradd --uid 1001 --gid 1001 --no-create-home --shell /bin/bash qlsad

WORKDIR /app

# Copy source as root (owns the files), then fix ownership
COPY . .

RUN chown -R qlsad:qlsad /app && \
    # Create celery beat schedule directory with correct ownership
    mkdir -p /app/celery_beat && \
    chown qlsad:qlsad /app/celery_beat && \
    # Remove dev artefacts
    find /app -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true && \
    find /app -name "*.pyc" -delete

USER qlsad

# ---------------------------------------------------------------------------
# Stage 3 — FastAPI API server
# ---------------------------------------------------------------------------
FROM runtime-base AS api

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["uvicorn", "backend.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4", \
     "--loop", "uvloop", \
     "--http", "httptools", \
     "--proxy-headers", \
     "--forwarded-allow-ips", "*", \
     "--log-level", "warning"]

# ---------------------------------------------------------------------------
# Stage 4 — Celery worker
# ---------------------------------------------------------------------------
FROM runtime-base AS celery

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["celery", "-A", "backend.workers.celery_app", "worker", \
     "-Q", "qlsad.critical,qlsad.high,qlsad.default,qlsad.bulk,qlsad.rag", \
     "--loglevel=info", \
     "--concurrency=4", \
     "--max-tasks-per-child=100", \
     "--max-memory-per-child=512000", \
     "--without-gossip", \
     "--without-mingle"]

# ---------------------------------------------------------------------------
# Stage 5 — Celery Beat scheduler
# ---------------------------------------------------------------------------
FROM runtime-base AS beat

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["celery", "-A", "backend.workers.celery_app", "beat", \
     "--loglevel=info", \
     "--scheduler", "celery.beat:PersistentScheduler", \
     "--schedule", "/app/celery_beat/celerybeat-schedule"]

# ---------------------------------------------------------------------------
# Stage 6 — Streamlit frontend
# ---------------------------------------------------------------------------
FROM runtime-base AS frontend

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["streamlit", "run", "frontend/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableCORS=false", \
     "--server.enableXsrfProtection=true", \
     "--browser.gatherUsageStats=false"]
