"""
QlSAD Well ORM Model
======================
Represents a petroleum well in the QlSAD database.
Every LAS dataset, seismic tie, and AI document
is linked back to a well record.
"""

from __future__ import annotations

import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import AuditMixin, Base, GeologicalContextMixin, UUIDPrimaryKeyMixin


class Well(UUIDPrimaryKeyMixin, AuditMixin, GeologicalContextMixin, Base):
    """
    Master well record.

    Stores identity, location, and drilling metadata for every well
    ingested into QlSAD.
    """

    __tablename__ = "wells"

    # Identity
    uwi: Mapped[str] = mapped_column(sa.String(64), unique=True, nullable=False, index=True,
                                      comment="Unique Well Identifier (UWI / API number)")
    name: Mapped[str] = mapped_column(sa.String(128), nullable=False,
                                       comment="Well display name")
    alias: Mapped[str | None] = mapped_column(sa.String(128), nullable=True,
                                               comment="Alternative well name or number")

    # Location
    field_name: Mapped[str | None] = mapped_column(sa.String(128), nullable=True, index=True)
    block: Mapped[str | None] = mapped_column(sa.String(32), nullable=True)
    latitude: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    longitude: Mapped[float | None] = mapped_column(sa.Double, nullable=True)
    x_coordinate: Mapped[float | None] = mapped_column(sa.Double, nullable=True,
                                                        comment="Easting (m)")
    y_coordinate: Mapped[float | None] = mapped_column(sa.Double, nullable=True,
                                                        comment="Northing (m)")
    coordinate_system: Mapped[str] = mapped_column(sa.String(64), default="WGS84")

    # Elevations
    kb_elevation_m: Mapped[float | None] = mapped_column(sa.Float, nullable=True,
                                                          comment="Kelly Bushing elevation (m)")
    ground_elevation_m: Mapped[float | None] = mapped_column(sa.Float, nullable=True)
    water_depth_m: Mapped[float | None] = mapped_column(sa.Float, nullable=True)

    # Drilling
    spud_date: Mapped[str | None] = mapped_column(sa.String(32), nullable=True)
    completion_date: Mapped[str | None] = mapped_column(sa.String(32), nullable=True)
    total_depth_m: Mapped[float | None] = mapped_column(sa.Float, nullable=True,
                                                         comment="Total drilled depth (m MD)")
    tvd_m: Mapped[float | None] = mapped_column(sa.Float, nullable=True,
                                                  comment="True vertical depth (m)")
    well_type: Mapped[str] = mapped_column(
        sa.String(32), default="EXPLORATION",
        comment="EXPLORATION | APPRAISAL | DEVELOPMENT | INJECTION | OBSERVATION",
    )
    well_status: Mapped[str] = mapped_column(
        sa.String(32), default="ACTIVE",
        comment="ACTIVE | P&A | SUSPENDED | PRODUCING | INJECTING",
    )

    # Operator
    operator: Mapped[str | None] = mapped_column(sa.String(128), nullable=True)
    company: Mapped[str | None] = mapped_column(sa.String(128), nullable=True)

    # Target
    target_formation: Mapped[str | None] = mapped_column(sa.String(128), nullable=True)

    # Raw metadata blob (any extra header info from LAS)
    extra_metadata: Mapped[dict | None] = mapped_column(sa.JSON, nullable=True)

    def __repr__(self) -> str:
        return f"<Well uwi={self.uwi!r} name={self.name!r} basin={self.basin!r}>"
