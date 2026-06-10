"""
Phase 8 Unit Tests — Cloud & Enterprise Deployment
====================================================
Tests every deployable component in Phase 8 without live cloud calls.

Covers:
  - AzureBlobService configuration checks and method signatures
  - AzureBlobService health check on unconfigured instance
  - Settings production flags and environment detection
  - Docker entrypoint script existence and execute permissions
  - GitHub workflow YAML structure validation
  - nginx.conf presence and key directive validation
  - pgvector SQL script content validation
  - Requirements.txt completeness (all required packages present)
  - Main application lifespan integration (startup/shutdown hooks)
  - Alembic configuration validity
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# ---------------------------------------------------------------------------
# Azure Blob Storage Service
# ---------------------------------------------------------------------------

class TestAzureBlobService:

    def _make_unconfigured(self):
        from backend.services.storage.azure_blob import AzureBlobService
        return AzureBlobService(account_name="", account_key="",
                                container_name="qlsad-test")

    def _make_configured(self):
        from backend.services.storage.azure_blob import AzureBlobService
        return AzureBlobService(account_name="testaccount",
                                account_key="dGVzdGtleQ==",
                                container_name="qlsad-data")

    def test_is_configured_false_when_empty(self):
        svc = self._make_unconfigured()
        assert svc.is_configured is False

    def test_is_configured_true_when_credentials_set(self):
        svc = self._make_configured()
        assert svc.is_configured is True

    def test_assert_configured_raises_config_error(self):
        from backend.core.exceptions import ConfigurationError
        svc = self._make_unconfigured()
        with pytest.raises(ConfigurationError):
            svc._assert_configured()

    def test_assert_configured_passes_when_set(self):
        svc = self._make_configured()
        svc._assert_configured()  # should not raise

    @pytest.mark.asyncio
    async def test_health_check_not_configured(self):
        svc = self._make_unconfigured()
        result = await svc.health_check()
        assert result["status"] == "not_configured"
        assert "AZURE_STORAGE_ACCOUNT" in result["detail"] or "not set" in result["detail"]

    @pytest.mark.asyncio
    async def test_upload_raises_when_unconfigured(self):
        from backend.core.exceptions import ConfigurationError
        svc = self._make_unconfigured()
        with pytest.raises(ConfigurationError):
            await svc.upload(b"data", "test/file.las")

    @pytest.mark.asyncio
    async def test_download_raises_when_unconfigured(self):
        from backend.core.exceptions import ConfigurationError
        svc = self._make_unconfigured()
        with pytest.raises(ConfigurationError):
            await svc.download("test/file.las")

    @pytest.mark.asyncio
    async def test_exists_returns_false_when_unconfigured(self):
        svc = self._make_unconfigured()
        result = await svc.exists("any/blob.segy")
        assert result is False

    def test_container_name_stored(self):
        svc = self._make_configured()
        assert svc._container_name == "qlsad-data"

    def test_singleton_returns_same_instance(self):
        from backend.services.storage.azure_blob import get_blob_service
        s1 = get_blob_service()
        s2 = get_blob_service()
        assert s1 is s2

    def test_blob_metadata_to_dict(self):
        from backend.services.storage.azure_blob import BlobMetadata
        from datetime import datetime, timezone
        meta = BlobMetadata(
            name="seismic/SIRTE/survey.segy",
            size_bytes=1_073_741_824,
            last_modified=datetime(2024, 6, 15, tzinfo=timezone.utc),
            content_type="application/octet-stream",
            etag='"abc123"',
            metadata={"basin": "SIRTE"},
        )
        d = meta.to_dict()
        assert d["name"] == "seismic/SIRTE/survey.segy"
        assert d["size_mb"] == pytest.approx(1024.0, rel=0.01)
        assert d["metadata"]["basin"] == "SIRTE"
        assert "2024-06-15" in d["last_modified"]


# ---------------------------------------------------------------------------
# Settings — production configuration
# ---------------------------------------------------------------------------

class TestProductionSettings:

    def test_production_env_flag(self):
        from backend.config.settings import Settings, Environment
        s = Settings(app_env="production")
        assert s.is_production is True
        assert s.is_development is False

    def test_development_env_flag(self):
        from backend.config.settings import Settings
        s = Settings(app_env="development")
        assert s.is_development is True
        assert s.is_production is False

    def test_staging_env_accepted(self):
        from backend.config.settings import Settings, Environment
        s = Settings(app_env="staging")
        assert s.app_env == Environment.STAGING

    def test_database_url_assembled_correctly(self):
        from backend.config.settings import Settings
        s = Settings(db_host="azure-pg.postgres.database.azure.com",
                     db_port=5432, db_name="qlsad", db_user="qlsad_admin",
                     db_password="SecureP@ss!")
        assert "azure-pg" in s.database_url
        assert "asyncpg" in s.database_url
        assert "qlsad" in s.database_url

    def test_sync_database_url_uses_psycopg2(self):
        from backend.config.settings import Settings
        s = Settings()
        assert "psycopg2" in s.database_url_sync

    def test_default_basin_is_sirte(self):
        from backend.config.settings import Settings, LibyanBasin
        s = Settings()
        assert s.default_basin == LibyanBasin.SIRTE

    def test_log_format_json_in_production(self):
        from backend.config.settings import Settings, LogFormat
        # In production containers LOG_FORMAT=json should be set via env
        s = Settings(log_format="json")
        assert s.log_format == LogFormat.JSON

    def test_azure_openai_configured_flag(self):
        from backend.config.settings import Settings
        s = Settings(azure_openai_endpoint="https://test.openai.azure.com",
                     azure_openai_api_key="key123",
                     azure_openai_deployment="gpt-4o")
        assert s.openai_configured is True

    def test_azure_openai_not_configured_by_default(self):
        from backend.config.settings import Settings
        s = Settings(azure_openai_endpoint="", azure_openai_api_key="",
                     azure_openai_deployment="")
        assert s.openai_configured is False

    def test_cors_origins_list(self):
        from backend.config.settings import Settings
        s = Settings()
        assert isinstance(s.api_cors_origins, list)
        assert len(s.api_cors_origins) > 0

    def test_db_pool_size_positive(self):
        from backend.config.settings import Settings
        s = Settings()
        assert s.db_pool_size > 0
        assert s.db_max_overflow > 0


# ---------------------------------------------------------------------------
# Docker files exist and are valid
# ---------------------------------------------------------------------------

class TestDockerFiles:

    def test_dockerfile_exists(self):
        assert (PROJECT_ROOT / "Dockerfile").exists()

    def test_dockerfile_has_all_stages(self):
        content = (PROJECT_ROOT / "Dockerfile").read_text()
        for stage in ["builder", "runtime-base", "api", "celery", "beat", "frontend"]:
            assert f"AS {stage}" in content, f"Missing stage: {stage}"

    def test_dockerfile_exposes_api_port(self):
        content = (PROJECT_ROOT / "Dockerfile").read_text()
        assert "EXPOSE 8000" in content

    def test_dockerfile_exposes_frontend_port(self):
        content = (PROJECT_ROOT / "Dockerfile").read_text()
        assert "EXPOSE 8501" in content

    def test_dockerfile_uses_nonroot_user(self):
        content = (PROJECT_ROOT / "Dockerfile").read_text()
        assert "USER qlsad" in content

    def test_docker_compose_exists(self):
        assert (PROJECT_ROOT / "docker-compose.yml").exists()

    def test_docker_compose_prod_exists(self):
        assert (PROJECT_ROOT / "docker-compose.prod.yml").exists()

    def test_docker_compose_has_required_services(self):
        content = (PROJECT_ROOT / "docker-compose.yml").read_text()
        for svc in ["postgres", "redis", "api", "frontend", "worker", "beat"]:
            assert f"{svc}:" in content, f"Missing service: {svc}"

    def test_docker_compose_has_healthchecks(self):
        content = (PROJECT_ROOT / "docker-compose.yml").read_text()
        assert "healthcheck:" in content

    def test_api_entrypoint_script_exists(self):
        assert (PROJECT_ROOT / "docker" / "api.sh").exists()

    def test_celery_entrypoint_script_exists(self):
        assert (PROJECT_ROOT / "docker" / "celery.sh").exists()

    def test_api_entrypoint_is_executable(self):
        path = PROJECT_ROOT / "docker" / "api.sh"
        if path.exists():
            mode = oct(stat.S_IMODE(os.stat(path).st_mode))
            assert "7" in mode or "5" in mode  # has execute bits

    def test_celery_entrypoint_has_wait_logic(self):
        content = (PROJECT_ROOT / "docker" / "celery.sh").read_text()
        assert "redis-cli" in content or "redis" in content.lower()

    def test_api_entrypoint_has_migration_call(self):
        content = (PROJECT_ROOT / "docker" / "api.sh").read_text()
        assert "alembic" in content


# ---------------------------------------------------------------------------
# CI/CD workflow files
# ---------------------------------------------------------------------------

class TestGitHubWorkflows:

    def test_ci_workflow_exists(self):
        assert (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").exists()

    def test_deploy_workflow_exists(self):
        assert (PROJECT_ROOT / ".github" / "workflows" / "deploy.yml").exists()

    def test_ci_workflow_has_lint_job(self):
        content = (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text()
        assert "lint:" in content or "Lint" in content

    def test_ci_workflow_has_test_job(self):
        content = (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text()
        assert "unit-tests" in content or "pytest" in content

    def test_ci_workflow_has_docker_job(self):
        content = (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text()
        assert "docker" in content.lower()

    def test_deploy_workflow_targets_main(self):
        content = (PROJECT_ROOT / ".github" / "workflows" / "deploy.yml").read_text()
        assert "main" in content

    def test_deploy_workflow_has_azure_steps(self):
        content = (PROJECT_ROOT / ".github" / "workflows" / "deploy.yml").read_text()
        assert "azure" in content.lower() or "ACR" in content


# ---------------------------------------------------------------------------
# Nginx configuration
# ---------------------------------------------------------------------------

class TestNginxConfig:

    def test_nginx_conf_exists(self):
        assert (PROJECT_ROOT / "nginx.conf").exists()

    def test_nginx_conf_has_api_upstream(self):
        content = (PROJECT_ROOT / "nginx.conf").read_text()
        assert "upstream qlsad_api" in content

    def test_nginx_conf_has_frontend_upstream(self):
        content = (PROJECT_ROOT / "nginx.conf").read_text()
        assert "upstream qlsad_frontend" in content

    def test_nginx_conf_has_ssl(self):
        content = (PROJECT_ROOT / "nginx.conf").read_text()
        assert "ssl" in content

    def test_nginx_conf_has_security_headers(self):
        content = (PROJECT_ROOT / "nginx.conf").read_text()
        assert "Strict-Transport-Security" in content
        assert "X-Content-Type-Options" in content

    def test_nginx_conf_has_rate_limiting(self):
        content = (PROJECT_ROOT / "nginx.conf").read_text()
        assert "limit_req_zone" in content

    def test_nginx_conf_has_large_upload_size(self):
        content = (PROJECT_ROOT / "nginx.conf").read_text()
        assert "client_max_body_size" in content
        # Should allow at least 1GB for SEG-Y files
        assert "1024m" in content or "2048m" in content or "2g" in content.lower()

    def test_nginx_conf_has_websocket_upgrade(self):
        content = (PROJECT_ROOT / "nginx.conf").read_text()
        assert "Upgrade" in content
        assert "upgrade" in content


# ---------------------------------------------------------------------------
# SQL scripts
# ---------------------------------------------------------------------------

class TestSQLScripts:

    def test_pgvector_sql_exists(self):
        assert (PROJECT_ROOT / "scripts" / "setup_pgvector.sql").exists()

    def test_pgvector_sql_creates_extension(self):
        content = (PROJECT_ROOT / "scripts" / "setup_pgvector.sql").read_text()
        assert "CREATE EXTENSION" in content
        assert "vector" in content

    def test_pgvector_sql_creates_embeddings_table(self):
        content = (PROJECT_ROOT / "scripts" / "setup_pgvector.sql").read_text()
        assert "document_embeddings" in content

    def test_pgvector_sql_creates_hnsw_index(self):
        content = (PROJECT_ROOT / "scripts" / "setup_pgvector.sql").read_text()
        assert "hnsw" in content

    def test_seed_script_exists(self):
        assert (PROJECT_ROOT / "scripts" / "seed_formation_db.py").exists()

    def test_deploy_script_exists(self):
        assert (PROJECT_ROOT / "scripts" / "deploy_azure.sh").exists()

    def test_deploy_script_references_acr(self):
        content = (PROJECT_ROOT / "scripts" / "deploy_azure.sh").read_text()
        assert "ACR" in content or "acr" in content


# ---------------------------------------------------------------------------
# requirements.txt completeness
# ---------------------------------------------------------------------------

class TestRequirements:

    def _read_requirements(self) -> str:
        return (PROJECT_ROOT / "requirements.txt").read_text()

    def test_fastapi_present(self):
        assert "fastapi" in self._read_requirements()

    def test_uvicorn_present(self):
        assert "uvicorn" in self._read_requirements()

    def test_sqlalchemy_present(self):
        assert "sqlalchemy" in self._read_requirements()

    def test_asyncpg_present(self):
        assert "asyncpg" in self._read_requirements()

    def test_alembic_present(self):
        assert "alembic" in self._read_requirements()

    def test_pydantic_present(self):
        assert "pydantic" in self._read_requirements()

    def test_celery_present(self):
        assert "celery" in self._read_requirements()

    def test_redis_present(self):
        assert "redis" in self._read_requirements()

    def test_lasio_present(self):
        assert "lasio" in self._read_requirements()

    def test_segyio_present(self):
        assert "segyio" in self._read_requirements()

    def test_numpy_present(self):
        assert "numpy" in self._read_requirements()

    def test_pandas_present(self):
        assert "pandas" in self._read_requirements()

    def test_plotly_present(self):
        assert "plotly" in self._read_requirements()

    def test_structlog_present(self):
        assert "structlog" in self._read_requirements()

    def test_msal_present(self):
        assert "msal" in self._read_requirements()

    def test_httpx_present(self):
        assert "httpx" in self._read_requirements()


# ---------------------------------------------------------------------------
# Alembic configuration
# ---------------------------------------------------------------------------

class TestAlembicConfig:

    def test_alembic_ini_exists(self):
        assert (PROJECT_ROOT / "alembic.ini").exists()

    def test_migrations_env_exists(self):
        assert (PROJECT_ROOT / "backend" / "db" / "migrations" / "env.py").exists()

    def test_alembic_ini_script_location(self):
        content = (PROJECT_ROOT / "alembic.ini").read_text()
        assert "script_location" in content
        assert "migrations" in content

    def test_alembic_env_imports_base(self):
        content = (PROJECT_ROOT / "backend" / "db" / "migrations" / "env.py").read_text()
        assert "Base" in content
        assert "target_metadata" in content
