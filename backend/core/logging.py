"""
QlSAD Logging Configuration
=============================
Provides structured, contextual logging via structlog.

Supports two output modes controlled by LOG_FORMAT env variable:
  - text  → human-readable console output for development
  - json  → structured JSON output for production / Azure Monitor

Usage::

    from backend.core.logging import get_logger

    logger = get_logger(__name__)
    logger.info("las_file_parsed", filename="well_A.las", curves=12)
    logger.warning("missing_curve", curve="RHOB", well="A-01")
    logger.error("db_connection_failed", error=str(e))
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from backend.config.settings import LogFormat, get_settings


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_log_level(level_str: str) -> int:
    """Convert a string log level name to its numeric equivalent."""
    return getattr(logging, level_str.upper(), logging.INFO)


def _build_shared_processors(
    settings_fmt: LogFormat,
) -> list[Any]:
    """
    Return the list of structlog processors shared between
    stdlib and structlog pipelines.
    """
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.ExceptionRenderer(),
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def configure_logging() -> None:
    """
    Configure the application-wide logging pipeline.

    Must be called **once** at application startup — in main.py for the
    backend and in app.py for the Streamlit frontend.
    """
    settings = get_settings()
    level = _get_log_level(settings.log_level.value)
    use_json = settings.log_format == LogFormat.JSON

    shared_processors = _build_shared_processors(settings.log_format)

    # --- stdlib root logger -----------------------------------------------
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )
    # Quiet noisy third-party loggers in production
    if settings.is_production:
        for noisy in ("uvicorn.access", "httpx", "httpcore", "asyncio"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    # --- structlog configuration ------------------------------------------
    if use_json:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Attach the structlog formatter to the root stdlib handler
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processor=renderer,
    )
    root_handler = logging.StreamHandler(sys.stdout)
    root_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(root_handler)
    root_logger.setLevel(level)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Return a named structlog logger.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A bound structlog logger with contextual key/value support.

    Example::

        logger = get_logger(__name__)
        logger.info("well_loaded", well_id="A-01", depth_range="0-3500m")
    """
    return structlog.get_logger(name)


def bind_request_context(
    *,
    request_id: str,
    user_id: str | None = None,
    well_id: str | None = None,
    basin: str | None = None,
) -> None:
    """
    Bind contextual fields to the current async context so they appear
    automatically on every log line within the same request lifecycle.

    Args:
        request_id: Unique request identifier (UUID).
        user_id:    Authenticated user identifier (optional).
        well_id:    Active well identifier for geological workflows (optional).
        basin:      Active Libyan basin context (optional).
    """
    ctx: dict[str, Any] = {"request_id": request_id}
    if user_id:
        ctx["user_id"] = user_id
    if well_id:
        ctx["well_id"] = well_id
    if basin:
        ctx["basin"] = basin
    structlog.contextvars.bind_contextvars(**ctx)


def clear_request_context() -> None:
    """Clear all bound context variables (call at end of request)."""
    structlog.contextvars.clear_contextvars()
