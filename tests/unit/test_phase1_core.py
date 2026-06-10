"""
Unit tests — Phase 1 core components
========================================
Tests for:
  - Settings loading and validation
  - Exception hierarchy
  - Health endpoints
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.config.settings import (
    Environment,
    LibyanBasin,
    LogLevel,
    Settings,
)
from backend.core.exceptions import (
    DuplicateRecordError,
    FormationNotFoundError,
    LASParseError,
    QlSADError,
    RecordNotFoundError,
)


# ---------------------------------------------------------------------------
# Settings tests
# ---------------------------------------------------------------------------

class TestSettings:
    def test_default_basin_is_sirte(self, test_settings):
        """Geological default must be Sirte Basin for Libyan workflows."""
        assert test_settings.default_basin == LibyanBasin.SIRTE

    def test_default_country_is_libya(self, test_settings):
        assert test_settings.default_country == "LY"

    def test_database_url_assembled(self):
        """DATABASE_URL is auto-constructed from individual DB_ fields."""
        s = Settings(
            db_host="myhost",
            db_port=5432,
            db_name="mydb",
            db_user="myuser",
            db_password="secret",
        )
        assert "myhost" in s.database_url
        assert "mydb" in s.database_url
        assert "asyncpg" in s.database_url

    def test_database_url_sync_uses_psycopg2(self):
        s = Settings()
        assert "psycopg2" in s.database_url_sync

    def test_azure_configured_false_when_empty(self):
        s = Settings(
            azure_tenant_id="",
            azure_client_id="",
            azure_client_secret="",
        )
        assert s.azure_configured is False

    def test_azure_configured_true_when_populated(self):
        s = Settings(
            azure_tenant_id="tid",
            azure_client_id="cid",
            azure_client_secret="csec",
        )
        assert s.azure_configured is True

    def test_is_production_flag(self):
        s = Settings(app_env="production")
        assert s.is_production is True
        assert s.is_development is False

    def test_is_development_flag(self):
        s = Settings(app_env="development")
        assert s.is_development is True
        assert s.is_production is False

    def test_log_level_default(self):
        s = Settings()
        assert s.log_level == LogLevel.DEBUG


# ---------------------------------------------------------------------------
# Exception hierarchy tests
# ---------------------------------------------------------------------------

class TestExceptions:
    def test_base_exception_attributes(self):
        exc = QlSADError("something went wrong", details={"key": "val"})
        assert exc.message == "something went wrong"
        assert exc.code == "qlsad_error"
        assert exc.details == {"key": "val"}

    def test_record_not_found_error(self):
        exc = RecordNotFoundError("well", identifier="A-01")
        assert "A-01" in exc.message
        assert exc.code == "record_not_found"
        assert exc.details["resource"] == "well"
        assert exc.details["identifier"] == "A-01"

    def test_duplicate_record_error(self):
        exc = DuplicateRecordError("well", "uwi", "A-01")
        assert exc.code == "duplicate_record"
        assert exc.details["field"] == "uwi"

    def test_las_parse_error(self):
        exc = LASParseError("well_A.las", "missing ~C section")
        assert "well_A.las" in exc.message
        assert exc.code == "las_parse_error"

    def test_formation_not_found_error(self):
        exc = FormationNotFoundError("Zelten", "SIRTE")
        assert "Zelten" in exc.message
        assert exc.code == "formation_not_found"
        assert exc.details["basin"] == "SIRTE"

    def test_exceptions_are_qlsad_subclasses(self):
        """All domain exceptions must be catchable as QlSADError."""
        assert issubclass(RecordNotFoundError, QlSADError)
        assert issubclass(LASParseError, QlSADError)
        assert issubclass(FormationNotFoundError, QlSADError)


# ---------------------------------------------------------------------------
# API health endpoint tests
# ---------------------------------------------------------------------------

class TestHealthEndpoints:
    @pytest.mark.asyncio
    async def test_health_returns_200(self, test_client):
        response = await test_client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    @pytest.mark.asyncio
    async def test_health_returns_version(self, test_client):
        response = await test_client.get("/api/v1/health")
        data = response.json()
        assert "version" in data
        assert data["version"]  # non-empty

    @pytest.mark.asyncio
    async def test_readiness_includes_services(self, test_client):
        response = await test_client.get("/api/v1/readiness")
        data = response.json()
        assert "database" in data
        assert "services" in data
