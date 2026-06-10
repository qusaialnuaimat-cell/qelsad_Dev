"""
QlSAD Database Session Management
====================================
Provides the async SQLAlchemy engine, session factory, and FastAPI dependency.

Design decisions:
- Async engine (asyncpg) for non-blocking I/O across all API routes.
- Connection pooling with configurable size from Settings.
- A synchronous engine is also exposed for Alembic migrations.

Usage in FastAPI routes::

    from backend.db.session import get_db_session
    from sqlalchemy.ext.asyncio import AsyncSession
    from fastapi import Depends

    @router.get("/wells")
    async def list_wells(db: AsyncSession = Depends(get_db_session)):
        ...

Usage in services::

    from backend.db.session import async_session_factory
    async with async_session_factory() as session:
        ...
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Engine — module-level singletons
# ---------------------------------------------------------------------------

_async_engine: AsyncEngine | None = None


def get_async_engine() -> AsyncEngine:
    """Return (or lazily create) the shared async SQLAlchemy engine."""
    global _async_engine
    if _async_engine is None:
        settings = get_settings()
        _async_engine = create_async_engine(
            settings.database_url,
            echo=settings.db_echo,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_pre_ping=True,          # validate connections before use
            pool_recycle=3600,           # recycle stale connections after 1 h
        )
        logger.info(
            "database_engine_created",
            host=settings.db_host,
            port=settings.db_port,
            database=settings.db_name,
        )
    return _async_engine


# ---------------------------------------------------------------------------
# Session factory
# ---------------------------------------------------------------------------

def _build_session_factory() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=get_async_engine(),
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )


# Lazily initialised session factory
_session_factory: async_sessionmaker[AsyncSession] | None = None


def async_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the shared async session factory."""
    global _session_factory
    if _session_factory is None:
        _session_factory = _build_session_factory()
    return _session_factory


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------

async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that yields a transactional async database session.

    The session is automatically committed on success and rolled back on
    exception. The connection is returned to the pool when the context exits.

    Example::

        @router.post("/wells")
        async def create_well(
            payload: WellCreate,
            db: AsyncSession = Depends(get_db_session),
        ):
            ...
    """
    factory = async_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

async def check_database_connectivity() -> dict[str, Any]:
    """
    Execute a lightweight connectivity check against the database.

    Returns:
        A dict with keys ``status`` (``ok`` | ``error``) and ``detail``.
    """
    try:
        async with async_session_factory()() as session:
            result = await session.execute(text("SELECT 1"))
            result.scalar()
        return {"status": "ok", "detail": "database reachable"}
    except Exception as exc:  # noqa: BLE001
        logger.error("database_health_check_failed", error=str(exc))
        return {"status": "error", "detail": str(exc)}


# ---------------------------------------------------------------------------
# Teardown
# ---------------------------------------------------------------------------

async def close_database() -> None:
    """Dispose the async engine — call during application shutdown."""
    global _async_engine, _session_factory
    if _async_engine is not None:
        await _async_engine.dispose()
        logger.info("database_engine_disposed")
        _async_engine = None
        _session_factory = None
