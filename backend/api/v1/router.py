"""
QlSAD API v1 Router
=====================
Registers all phase routers. Every phase that has been built is wired here.
"""
from __future__ import annotations
from fastapi import APIRouter
from backend.config.settings import get_settings
from backend.db.session import check_database_connectivity
from backend.schemas.base import HealthStatus

api_v1_router = APIRouter()

# ---------------------------------------------------------------------------
# Health & readiness
# ---------------------------------------------------------------------------
@api_v1_router.get("/health", response_model=HealthStatus, tags=["Platform"])
async def health_check() -> HealthStatus:
    settings = get_settings()
    return HealthStatus(status="ok", version=settings.app_version,
                        environment=settings.app_env.value)

@api_v1_router.get("/readiness", response_model=HealthStatus, tags=["Platform"])
async def readiness_check() -> HealthStatus:
    settings = get_settings()
    db_status = await check_database_connectivity()
    overall = "ok" if db_status["status"] == "ok" else "degraded"
    return HealthStatus(
        status=overall, version=settings.app_version,
        environment=settings.app_env.value, database=db_status,
        services={
            "azure": "configured" if settings.azure_configured else "not_configured",
            "openai": "configured" if settings.openai_configured else "not_configured",
        },
    )

# ---------------------------------------------------------------------------
# Phase 2 — SharePoint & Enterprise Retrieval
# ---------------------------------------------------------------------------
from backend.api.v1.sharepoint import router as sharepoint_router
api_v1_router.include_router(sharepoint_router, prefix="/sharepoint", tags=["SharePoint"])

# ---------------------------------------------------------------------------
# Phase 3 — LAS & Petrophysics
# ---------------------------------------------------------------------------
from backend.api.v1.las import router as las_router
api_v1_router.include_router(las_router, prefix="/las", tags=["Well Logs"])

# ---------------------------------------------------------------------------
# Phase 4 — AI Geological Intelligence
# ---------------------------------------------------------------------------
from backend.api.v1.ai import router as ai_router
api_v1_router.include_router(ai_router, prefix="/ai", tags=["AI"])

# ---------------------------------------------------------------------------
# Phase 5 — Seismic
# ---------------------------------------------------------------------------
from backend.api.v1.seismic import router as seismic_router
api_v1_router.include_router(seismic_router, prefix="/seismic", tags=["Seismic"])

# ---------------------------------------------------------------------------
# Phase 6 — Jobs / Async Processing
# ---------------------------------------------------------------------------
from backend.api.v1.jobs import router as jobs_router
api_v1_router.include_router(jobs_router, prefix="/jobs", tags=["Jobs"])
