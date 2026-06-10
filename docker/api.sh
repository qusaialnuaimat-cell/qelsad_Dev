#!/usr/bin/env bash
# =============================================================================
# QlSAD — API container entrypoint
# =============================================================================
set -euo pipefail

echo "[api.sh] Starting QlSAD FastAPI backend..."
echo "[api.sh] Environment: ${APP_ENV:-development}"
echo "[api.sh] Workers:     ${API_WORKERS:-4}"

# Wait for PostgreSQL to be ready
MAX_RETRIES=30
RETRY=0
until python -c "
import asyncio, asyncpg, os, sys
async def check():
    try:
        conn = await asyncpg.connect(
            host=os.getenv('DB_HOST','localhost'),
            port=int(os.getenv('DB_PORT','5432')),
            user=os.getenv('DB_USER','qlsad_user'),
            password=os.getenv('DB_PASSWORD',''),
            database=os.getenv('DB_NAME','qlsad'),
        )
        await conn.close()
    except Exception as e:
        sys.exit(1)
asyncio.run(check())
" 2>/dev/null; do
    RETRY=$((RETRY+1))
    if [ $RETRY -ge $MAX_RETRIES ]; then
        echo "[api.sh] ERROR: PostgreSQL not ready after $MAX_RETRIES attempts. Exiting."
        exit 1
    fi
    echo "[api.sh] Waiting for PostgreSQL... ($RETRY/$MAX_RETRIES)"
    sleep 2
done
echo "[api.sh] PostgreSQL is ready."

# Wait for Redis
REDIS_HOST=$(python -c "
import os
url = os.getenv('REDIS_URL','redis://localhost:6379/0')
print(url.split('//')[1].split(':')[0])
")
until redis-cli -h "${REDIS_HOST}" ping > /dev/null 2>&1; do
    echo "[api.sh] Waiting for Redis at ${REDIS_HOST}..."
    sleep 2
done
echo "[api.sh] Redis is ready."

# Run Alembic migrations on startup
echo "[api.sh] Running database migrations..."
alembic upgrade head
echo "[api.sh] Migrations complete."

# Select uvicorn command based on environment
if [ "${APP_ENV:-development}" = "production" ]; then
    exec uvicorn backend.main:app \
        --host 0.0.0.0 \
        --port "${API_PORT:-8000}" \
        --workers "${API_WORKERS:-4}" \
        --loop uvloop \
        --http httptools \
        --proxy-headers \
        --forwarded-allow-ips "*" \
        --log-level warning \
        --access-log
else
    exec uvicorn backend.main:app \
        --host 0.0.0.0 \
        --port "${API_PORT:-8000}" \
        --reload \
        --log-level info
fi
