"""
QlSAD Configuration Management
================================
Centralised settings loaded from environment variables and .env file.
All downstream modules import from this module — never read os.environ directly.

Geological defaults are pre-configured for Libyan / North African workflows.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from typing import Any

from pydantic import AnyHttpUrl, PostgresDsn, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogFormat(str, Enum):
    TEXT = "text"
    JSON = "json"


class DepthUnit(str, Enum):
    METERS = "M"
    FEET = "FT"


class TemperatureUnit(str, Enum):
    CELSIUS = "C"
    FAHRENHEIT = "F"


class PressureUnit(str, Enum):
    PSI = "PSI"
    BAR = "BAR"
    MPA = "MPA"
    KPA = "KPA"


class LibyanBasin(str, Enum):
    SIRTE = "SIRTE"
    MURZUQ = "MURZUQ"
    GHADAMES = "GHADAMES"
    CYRENAICA = "CYRENAICA"
    KUFRA = "KUFRA"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """
    QlSAD application settings.

    Values are loaded (in order of precedence):
      1. Environment variables
      2. .env file
      3. Default values defined here
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    app_env: Environment = Environment.DEVELOPMENT
    app_name: str = "QlSAD"
    app_version: str = "0.1.0"
    app_secret_key: str = "insecure-default-change-in-production"
    debug: bool = True

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    log_level: LogLevel = LogLevel.DEBUG
    log_format: LogFormat = LogFormat.TEXT

    # ------------------------------------------------------------------
    # Backend API
    # ------------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_prefix: str = "/api/v1"
    api_cors_origins: list[str] = [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]

    @field_validator("api_cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):
        """Accept JSON array string or comma-separated string from .env"""
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                import json
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @field_validator("api_cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):
        """Accept JSON array string or comma-separated string from .env"""
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                import json
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @field_validator("api_cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):
        """Accept JSON array string or comma-separated string from .env"""
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                import json
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    # ------------------------------------------------------------------
    # Database — individual parts
    # ------------------------------------------------------------------
    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "qlsad"
    db_user: str = "qlsad_user"
    db_password: str = "change-me"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_echo: bool = False

    # Computed field — populated by model_validator
    database_url: str = ""

    @model_validator(mode="after")
    def assemble_database_url(self) -> "Settings":
        if not self.database_url:
            self.database_url = (
                f"postgresql+asyncpg://{self.db_user}:{self.db_password}"
                f"@{self.db_host}:{self.db_port}/{self.db_name}"
            )
        return self

    # Sync URL for Alembic migrations (asyncpg not supported by Alembic)
    @property
    def database_url_sync(self) -> str:
        return (
            f"postgresql+psycopg2://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    # ------------------------------------------------------------------
    # Azure (Phase 2+)
    # ------------------------------------------------------------------
    azure_tenant_id: str = ""
    azure_client_id: str = ""
    azure_client_secret: str = ""
    azure_subscription_id: str = ""

    # ------------------------------------------------------------------
    # Azure OpenAI (Phase 4)
    # ------------------------------------------------------------------
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = ""
    azure_openai_api_version: str = "2024-02-01"

    # ------------------------------------------------------------------
    # Azure Blob Storage (Phase 8)
    # ------------------------------------------------------------------
    azure_storage_account: str = ""
    azure_storage_key: str = ""
    azure_storage_container: str = "qlsad-data"

    # ------------------------------------------------------------------
    # Redis / Celery (Phase 6)
    # ------------------------------------------------------------------
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # ------------------------------------------------------------------
    # SharePoint (Phase 2)
    # ------------------------------------------------------------------
    sharepoint_site_url: str = ""
    sharepoint_tenant_name: str = ""

    # ------------------------------------------------------------------
    # Geological Defaults — Libya / Sirte Basin
    # ------------------------------------------------------------------
    default_basin: LibyanBasin = LibyanBasin.SIRTE
    default_country: str = "LY"
    default_depth_unit: DepthUnit = DepthUnit.METERS
    default_temperature_unit: TemperatureUnit = TemperatureUnit.CELSIUS
    default_pressure_unit: PressureUnit = PressureUnit.PSI

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def is_production(self) -> bool:
        return self.app_env == Environment.PRODUCTION

    @property
    def is_development(self) -> bool:
        return self.app_env == Environment.DEVELOPMENT

    @property
    def azure_configured(self) -> bool:
        """Returns True when minimum Azure credentials are present."""
        return all([
            self.azure_tenant_id,
            self.azure_client_id,
            self.azure_client_secret,
        ])

    @property
    def openai_configured(self) -> bool:
        """Returns True when Azure OpenAI credentials are present."""
        return all([
            self.azure_openai_endpoint,
            self.azure_openai_api_key,
            self.azure_openai_deployment,
        ])


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached application Settings singleton.

    Usage::

        from backend.config.settings import get_settings
        settings = get_settings()
    """
    return Settings()
