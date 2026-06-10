"""
QlSAD Pydantic Schema Bases
==============================
All QlSAD request/response schemas inherit from these base models.

Design principles:
  - ``RequestSchema``  → used for API inputs (POST / PUT bodies)
  - ``ResponseSchema`` → used for API outputs (serialised from ORM models)
  - ``PaginatedResponse[T]`` → standard wrapper for list endpoints

Usage::

    from backend.schemas.base import RequestSchema, ResponseSchema, PaginatedResponse

    class WellCreate(RequestSchema):
        uwi: str
        name: str
        basin: str = "SIRTE"

    class WellResponse(ResponseSchema):
        id: uuid.UUID
        uwi: str
        name: str
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class RequestSchema(BaseModel):
    """
    Base for all API request bodies (POST, PUT, PATCH).

    Strips leading/trailing whitespace from string fields by default.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        populate_by_name=True,
        extra="forbid",          # Reject unknown fields — prevents silent errors
    )


# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------

class ResponseSchema(BaseModel):
    """
    Base for all API response models.

    Configured to build from ORM model attributes (``from_attributes=True``)
    so FastAPI can serialise SQLAlchemy instances directly.
    """

    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
    )


# ---------------------------------------------------------------------------
# Audit response mixin
# ---------------------------------------------------------------------------

class AuditResponseMixin(ResponseSchema):
    """
    Adds standard audit fields to response schemas that correspond to
    models using ``AuditMixin``.
    """
    created_at: datetime
    updated_at: datetime
    created_by: str | None = None


# ---------------------------------------------------------------------------
# Paginated response wrapper
# ---------------------------------------------------------------------------

ItemT = TypeVar("ItemT")


class PaginatedResponse(BaseModel, Generic[ItemT]):
    """
    Standard wrapper returned by all list / paginated endpoints.

    Example response::

        {
            "items": [...],
            "total": 42,
            "limit": 20,
            "offset": 0,
            "has_more": true
        }
    """

    items: list[ItemT]
    total: int = Field(description="Total number of matching records")
    limit: int = Field(description="Page size requested")
    offset: int = Field(description="Offset from the beginning of the result set")
    has_more: bool = Field(description="Whether more records exist beyond this page")

    model_config = ConfigDict(from_attributes=True)


# ---------------------------------------------------------------------------
# Health / status schemas
# ---------------------------------------------------------------------------

class HealthStatus(ResponseSchema):
    """Response schema for /health and /readiness endpoints."""
    status: str = Field(description="ok | degraded | error")
    version: str
    environment: str
    database: dict[str, str] = Field(default_factory=dict)
    services: dict[str, str] = Field(default_factory=dict)


class ErrorDetail(ResponseSchema):
    """Standard error response body."""
    code: str
    message: str
    details: dict = Field(default_factory=dict)
