"""
QlSAD Test Configuration
==========================
Shared pytest fixtures and configuration for the entire test suite.

Fixtures provided:
  - ``settings``        — overridden Settings pointing to a test database
  - ``async_engine``    — in-memory SQLite async engine for unit tests
  - ``db_session``      — transactional async session (auto-rolls back)
  - ``test_client``     — FastAPI async test client

Run tests::

    pytest                          # all tests
    pytest tests/unit/              # unit tests only
    pytest -v --tb=short            # verbose with short tracebacks
    pytest -k "test_settings"       # run specific test
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import patch

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from backend.config.settings import Settings
from backend.db.base import Base
from backend.db.session import get_db_session


# ---------------------------------------------------------------------------
# pytest-asyncio mode
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: marks tests requiring a real database"
    )


@pytest.fixture(scope="session")
def event_loop_policy():
    return asyncio.DefaultEventLoopPolicy()


# ---------------------------------------------------------------------------
# Settings override
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def test_settings() -> Settings:
    """
    Returns a Settings instance configured for testing.
    Uses SQLite in-memory so tests run without PostgreSQL.
    """
    return Settings(
        app_env="development",
        debug=True,
        log_level="WARNING",          # Quieter logs during tests
        db_host="localhost",
        db_port=5432,
        db_name="qlsad_test",
        db_user="test",
        db_password="test",
        database_url="sqlite+aiosqlite:///:memory:",
    )


# ---------------------------------------------------------------------------
# Async database fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture(scope="session")
async def async_test_engine(test_settings):
    """Create an async SQLite engine and initialise the schema for tests."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(async_test_engine) -> AsyncGenerator[AsyncSession, None]:
    """
    Yield a transactional test session that is rolled back after each test.
    This keeps each test isolated without requiring database teardown.
    """
    factory = async_sessionmaker(
        bind=async_test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with factory() as session:
        async with session.begin():
            yield session
            await session.rollback()


# ---------------------------------------------------------------------------
# FastAPI test client
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def test_client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """
    Yield an HTTPX AsyncClient wired to the FastAPI app.

    The database dependency is overridden to use the test session.
    """
    from backend.main import app

    async def override_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_db

    async with AsyncClient(app=app, base_url="http://test") as client:
        yield client

    app.dependency_overrides.clear()
