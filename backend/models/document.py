"""
QlSAD Document & Embedding ORM Models
========================================
Persists ingested documents, their processing status, and
the pgvector embedding table for the RAG pipeline.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.base import AuditMixin, Base, GeologicalContextMixin, UUIDPrimaryKeyMixin


class Document(UUIDPrimaryKeyMixin, AuditMixin, GeologicalContextMixin, Base):
    """Tracks every document ingested into the QlSAD RAG knowledge base."""

    __tablename__ = "documents"

    filename: Mapped[str] = mapped_column(sa.String(512), nullable=False)
    source: Mapped[str] = mapped_column(sa.String(1024), nullable=False,
                                         comment="SharePoint URL or local path")
    document_type: Mapped[str] = mapped_column(sa.String(64), default="UNKNOWN",
                                                comment="FORMATION_EVALUATION | WELL_COMPLETION_REPORT | …")
    page_count: Mapped[int] = mapped_column(sa.Integer, default=0)
    total_words: Mapped[int] = mapped_column(sa.Integer, default=0)
    chunks_stored: Mapped[int] = mapped_column(sa.Integer, default=0)
    is_scanned: Mapped[bool] = mapped_column(sa.Boolean, default=False)
    classification_confidence: Mapped[float] = mapped_column(sa.Float, default=0.0)
    ingestion_status: Mapped[str] = mapped_column(sa.String(32), default="PENDING",
                                                    comment="PENDING | PROCESSING | COMPLETE | FAILED")
    error_message: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    file_hash: Mapped[str | None] = mapped_column(sa.String(64), nullable=True, index=True,
                                                    comment="SHA-256 of file bytes for deduplication")
    sharepoint_item_id: Mapped[str | None] = mapped_column(sa.String(256), nullable=True, index=True)
    extra_metadata: Mapped[dict | None] = mapped_column(sa.JSON, nullable=True)


class DocumentEmbedding(Base):
    """
    Stores text chunks and their vector embeddings for semantic search.

    In production, the ``vector`` column uses the pgvector ``vector`` type.
    Falls back to JSON storage for environments without pgvector installed.
    """

    __tablename__ = "document_embeddings"

    id: Mapped[str] = mapped_column(sa.String(64), primary_key=True,
                                     comment="Chunk UUID")
    text: Mapped[str] = mapped_column(sa.Text, nullable=False)
    source: Mapped[str | None] = mapped_column(sa.String(512), nullable=True, index=True)
    page: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    section: Mapped[str | None] = mapped_column(sa.String(256), nullable=True)
    document_type: Mapped[str | None] = mapped_column(sa.String(64), nullable=True, index=True)
    formation: Mapped[str | None] = mapped_column(sa.String(128), nullable=True, index=True)
    basin: Mapped[str | None] = mapped_column(sa.String(64), nullable=True, index=True)
    well: Mapped[str | None] = mapped_column(sa.String(128), nullable=True, index=True)
    token_count: Mapped[int] = mapped_column(sa.Integer, default=0)
    metadata: Mapped[str | None] = mapped_column(sa.Text, nullable=True,
                                                   comment="JSON-encoded extra metadata")
    # vector column managed by pgvector migration — stored as JSON fallback here
    vector_json: Mapped[str | None] = mapped_column(sa.Text, nullable=True,
                                                      comment="JSON array fallback when pgvector unavailable")
    created_at: Mapped[str | None] = mapped_column(sa.String(32), nullable=True)
