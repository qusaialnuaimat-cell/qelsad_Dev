"""
QlSAD FastAPI Application
===========================
Application factory and full startup/shutdown lifecycle.
All Phase 2–8 services are connected here.
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config.settings import get_settings
from backend.core.exceptions import QlSADError, RecordNotFoundError
from backend.core.logging import (
    bind_request_context, clear_request_context,
    configure_logging, get_logger,
)
from backend.db.session import check_database_connectivity, close_database
from backend.schemas.base import ErrorDetail, HealthStatus

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    configure_logging()
    settings = get_settings()
    logger.info("qlsad_starting", version=settings.app_version,
                environment=settings.app_env.value, basin=settings.default_basin.value)

    db_status = await check_database_connectivity()
    if db_status["status"] != "ok":
        logger.warning("database_not_reachable_on_startup", detail=db_status["detail"])
    else:
        logger.info("database_connected")

    yield

    # Shutdown — close all service clients in order
    await close_database()
    logger.info("database_closed")

    try:
        from backend.integrations.azure.graph_client import close_graph_client
        await close_graph_client()
        logger.info("graph_client_closed")
    except Exception:
        pass

    try:
        from backend.services.ai.client import close_openai_client
        await close_openai_client()
        logger.info("openai_client_closed")
    except Exception:
        pass

    try:
        from backend.cache.redis_client import close_redis
        await close_redis()
        logger.info("redis_closed")
    except Exception:
        pass

    logger.info("qlsad_shutdown_complete")


async def qlsad_exception_handler(request: Request, exc: QlSADError) -> JSONResponse:
    status_code = status.HTTP_404_NOT_FOUND if isinstance(exc, RecordNotFoundError) \
        else status.HTTP_400_BAD_REQUEST
    logger.warning("domain_exception", code=exc.code, message=exc.message, path=str(request.url))
    return JSONResponse(status_code=status_code,
                        content=ErrorDetail(code=exc.code, message=exc.message,
                                            details=exc.details).model_dump())


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled_exception", path=str(request.url), error=str(exc))
    return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        content=ErrorDetail(code="internal_server_error",
                                            message="An unexpected error occurred.").model_dump())


async def request_context_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())
    bind_request_context(request_id=request_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info("http_request", method=request.method, path=request.url.path,
                    status_code=getattr(response, "status_code", None), duration_ms=elapsed_ms)
        clear_request_context()
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="QlSAD — Libyan Geological Intelligence Platform",
        description="Enterprise subsurface interpretation platform for Libyan geology.",
        version=settings.app_version,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        openapi_url="/openapi.json" if not settings.is_production else None,
        lifespan=lifespan,
    )
    app.add_middleware(CORSMiddleware, allow_origins=settings.api_cors_origins,
                       allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
    app.middleware("http")(request_context_middleware)
    app.add_exception_handler(QlSADError, qlsad_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    from backend.api.v1.router import api_v1_router
    app.include_router(api_v1_router, prefix=settings.api_prefix)
    return app


app = create_app()
