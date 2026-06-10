"""
scripts/init_db.py
====================
Development helper — creates the database and applies all migrations.

Usage::

    python scripts/init_db.py

This script is intended for local development setup only.
Production databases are managed via the Alembic CI/CD pipeline.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncpg

from backend.config.settings import get_settings
from backend.core.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)


async def create_database_if_not_exists() -> None:
    """Create the PostgreSQL database if it doesn't already exist."""
    settings = get_settings()

    # Connect to the default 'postgres' maintenance database
    try:
        conn = await asyncpg.connect(
            host=settings.db_host,
            port=settings.db_port,
            user=settings.db_user,
            password=settings.db_password,
            database="postgres",
        )
    except Exception as e:
        logger.error("cannot_connect_to_postgres", error=str(e))
        raise SystemExit(1) from e

    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1",
            settings.db_name,
        )
        if not exists:
            await conn.execute(f'CREATE DATABASE "{settings.db_name}"')
            logger.info("database_created", name=settings.db_name)
        else:
            logger.info("database_already_exists", name=settings.db_name)
    finally:
        await conn.close()


async def main() -> None:
    settings = get_settings()
    logger.info(
        "init_db_start",
        host=settings.db_host,
        database=settings.db_name,
    )

    await create_database_if_not_exists()

    # Run Alembic migrations programmatically
    import subprocess
    result = subprocess.run(
        ["alembic", "upgrade", "head"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.error("alembic_migration_failed", stderr=result.stderr)
        raise SystemExit(1)

    logger.info("init_db_complete", output=result.stdout.strip())
    print("\n✅ QlSAD database initialised successfully.\n")


if __name__ == "__main__":
    asyncio.run(main())
