"""QlSAD Seismic Survey ORM Model — persists SEG-Y survey metadata."""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import AuditMixin, Base, GeologicalContextMixin, UUIDPrimaryKeyMixin


class SeismicSurvey(UUIDPrimaryKeyMixin, AuditMixin, GeologicalContextMixin, Base):
    """Metadata record for an ingested SEG-Y seismic survey."""

    __tablename__ = "seismic_surveys"

    filename: Mapped[str] = mapped_column(sa.String(512), nullable=False)
    survey_type: Mapped[str] = mapped_column(sa.String(8), default="3D",
                                              comment="2D | 3D")
    survey_name: Mapped[str | None] = mapped_column(sa.String(256), nullable=True)
    acquisition_year: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    operator: Mapped[str | None] = mapped_column(sa.String(128), nullable=True)
    processing_stage: Mapped[str] = mapped_column(sa.String(64), default="PSTM",
                                                    comment="RAW | PSTM | PSDM | FINAL_STACK")
    data_format: Mapped[str] = mapped_column(sa.String(64), default="IBM 32-bit float")

    # Geometry
    inline_min: Mapped[int] = mapped_column(sa.Integer, default=0)
    inline_max: Mapped[int] = mapped_column(sa.Integer, default=0)
    crossline_min: Mapped[int] = mapped_column(sa.Integer, default=0)
    crossline_max: Mapped[int] = mapped_column(sa.Integer, default=0)
    total_traces: Mapped[int] = mapped_column(sa.Integer, default=0)
    bin_size_il_m: Mapped[float] = mapped_column(sa.Float, default=0.0)
    bin_size_xl_m: Mapped[float] = mapped_column(sa.Float, default=0.0)

    # Timing
    sample_interval_ms: Mapped[float] = mapped_column(sa.Float, default=2.0)
    record_length_ms: Mapped[float] = mapped_column(sa.Float, default=4000.0)
    sample_count: Mapped[int] = mapped_column(sa.Integer, default=0)

    # Extent
    x_min: Mapped[float] = mapped_column(sa.Double, default=0.0)
    x_max: Mapped[float] = mapped_column(sa.Double, default=0.0)
    y_min: Mapped[float] = mapped_column(sa.Double, default=0.0)
    y_max: Mapped[float] = mapped_column(sa.Double, default=0.0)
    coordinate_units: Mapped[str] = mapped_column(sa.String(16), default="metres")

    # Storage
    file_size_bytes: Mapped[int] = mapped_column(sa.BigInteger, default=0)
    storage_path: Mapped[str | None] = mapped_column(sa.String(1024), nullable=True,
                                                       comment="Azure Blob Storage path")
    sharepoint_item_id: Mapped[str | None] = mapped_column(sa.String(256), nullable=True, index=True)
    ingestion_status: Mapped[str] = mapped_column(sa.String(32), default="PENDING")
    text_header_preview: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    extra_metadata: Mapped[dict | None] = mapped_column(sa.JSON, nullable=True)
