#!/usr/bin/env bash
# =============================================================================
# QlSAD — Celery worker entrypoint
# =============================================================================
set -euo pipefail

QUEUES="${CELERY_QUEUES:-qlsad.critical,qlsad.high,qlsad.default,qlsad.bulk,qlsad.rag}"
CONCURRENCY="${CELERY_CONCURRENCY:-4}"
WORKER_TYPE="${WORKER_TYPE:-default}"

echo "[celery.sh] Starting QlSAD Celery worker"
echo "[celery.sh] Type:        ${WORKER_TYPE}"
echo "[celery.sh] Queues:      ${QUEUES}"
echo "[celery.sh] Concurrency: ${CONCURRENCY}"

# Wait for Redis broker
REDIS_HOST=$(python -c "
import os
url = os.getenv('REDIS_URL','redis://localhost:6379/0')
print(url.split('//')[1].split(':')[0])
")
until redis-cli -h "${REDIS_HOST}" ping > /dev/null 2>&1; do
    echo "[celery.sh] Waiting for Redis at ${REDIS_HOST}..."
    sleep 2
done
echo "[celery.sh] Redis ready."

if [ "$WORKER_TYPE" = "beat" ]; then
    echo "[celery.sh] Starting Celery Beat scheduler..."
    exec celery -A backend.workers.celery_app beat \
        --loglevel=info \
        --scheduler celery.beat:PersistentScheduler
else
    exec celery -A backend.workers.celery_app worker \
        -Q "${QUEUES}" \
        --loglevel=info \
        --concurrency="${CONCURRENCY}" \
        --max-tasks-per-child=100 \
        --max-memory-per-child=512000 \
        --without-gossip \
        --without-mingle \
        --without-heartbeat
fi
