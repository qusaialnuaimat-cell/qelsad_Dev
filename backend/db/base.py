"""
QlSAD ORM Base & Mixins
=========================
All SQLAlchemy ORM models inherit from ``Base``.

Standard audit columns (created_at, updated_at, created_by) are provided
by ``AuditMixin`` and should be included on every domain table.

Usage::

    from backend.db.base import Base, AuditMixin
    import sqlalchemy as sa

    class Well(AuditMixin, Base):
        __tablename__ = "wells"
        id = sa.Column(sa.Integer, primary_key=True)
        uwi = sa.Column(sa.String(50), unique=True, nullable=False)
        ...
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


# ---------------------------------------------------------------------------
# Declarative base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """
    Shared declarative base for all QlSAD ORM models.

    Subclass this (along with ``AuditMixin``) to define a database table.
    """


# ---------------------------------------------------------------------------
# Mixins
# ---------------------------------------------------------------------------

class UUIDPrimaryKeyMixin:
    """
    Provides a UUID primary key column named ``id``.

    Prefer this over integer PKs for distributed safety and for entities
    that will be referenced across external systems (SharePoint, Azure).
    """

    id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        primary_key=True,
        default=uuid.uuid4,
        index=True,
        comment="Universally unique record identifier",
    )


class AuditMixin:
    """
    Provides standard audit timestamp columns.

    Columns:
        created_at  — timestamp of record creation (UTC)
        updated_at  — timestamp of last update (UTC, auto-updated)
        created_by  — identifier of the creating user (optional)
    """

    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        comment="UTC timestamp when this record was created",
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        comment="UTC timestamp of the most recent update",
    )
    created_by: Mapped[str | None] = mapped_column(
        sa.String(256),
        nullable=True,
        comment="Username or service account that created this record",
    )


class GeologicalContextMixin:
    """
    Provides standard Libyan geological context columns for entities
    that are scoped to a specific basin, well, or formation.

    Columns:
        basin       — Libyan basin identifier (SIRTE, MURZUQ, etc.)
        country     — ISO 3166-1 alpha-2 country code (default: LY)
    """

    basin: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        index=True,
        comment="Libyan basin: SIRTE | MURZUQ | GHADAMES | CYRENAICA | KUFRA",
    )
    country: Mapped[str] = mapped_column(
        sa.String(2),
        nullable=False,
        default="LY",
        comment="ISO 3166-1 alpha-2 country code",
    )
