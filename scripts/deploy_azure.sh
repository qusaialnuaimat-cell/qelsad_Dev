#!/usr/bin/env bash
# QlSAD Azure deployment helper
set -euo pipefail

REGISTRY="${ACR_LOGIN_SERVER:?Set ACR_LOGIN_SERVER}"
RG="${AZURE_RESOURCE_GROUP:?Set AZURE_RESOURCE_GROUP}"
ENV_NAME="${AZURE_CONTAINER_APP_ENV:?Set AZURE_CONTAINER_APP_ENV}"
TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD)}"
ENVIRONMENT="${DEPLOY_ENV:-staging}"
SUFFIX=$([ "$ENVIRONMENT" = "production" ] && echo "prod" || echo "stg")

echo "=== QlSAD Azure Deploy ==="
echo "Environment: $ENVIRONMENT | Tag: $TAG | Registry: $REGISTRY"

az acr login --name "${REGISTRY%%.*}"

echo "→ Building and pushing images..."
docker build --target api     -t "$REGISTRY/qlsad-api:$TAG"      .
docker build --target celery  -t "$REGISTRY/qlsad-worker:$TAG"   .
docker build --target frontend -t "$REGISTRY/qlsad-frontend:$TAG" .
docker push "$REGISTRY/qlsad-api:$TAG"
docker push "$REGISTRY/qlsad-worker:$TAG"
docker push "$REGISTRY/qlsad-frontend:$TAG"

echo "→ Running migrations..."
alembic upgrade head

echo "→ Deploying API..."
az containerapp update \
    --name "qlsad-api-$SUFFIX" \
    --resource-group "$RG" \
    --image "$REGISTRY/qlsad-api:$TAG"

echo "→ Deploying worker..."
az containerapp update \
    --name "qlsad-worker-$SUFFIX" \
    --resource-group "$RG" \
    --image "$REGISTRY/qlsad-worker:$TAG"

echo "→ Deploying frontend..."
az containerapp update \
    --name "qlsad-frontend-$SUFFIX" \
    --resource-group "$RG" \
    --image "$REGISTRY/qlsad-frontend:$TAG"

echo "✅ Deployment complete: $ENVIRONMENT @ $TAG"
