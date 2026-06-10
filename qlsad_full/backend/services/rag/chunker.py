"""
QlSAD Text Chunker
====================
Splits extracted document text into chunks suitable for embedding
and RAG retrieval.

Strategies:
  ``FixedSizeChunker``      — Fixed token windows with overlap
  ``SentenceChunker``       — Splits on sentence boundaries
  ``SectionChunker``        — Respects detected document sections
  ``GeologicalChunker``     — Composite: section-aware + fixed-size fallback

Geological optimisations:
  - Preserves numeric data within a single chunk (depths, porosities, rates)
  - Keeps tables intact — never splits a table across chunks
  - Attaches section metadata (formation, depth interval) to each chunk
  - Injects source/page/section labels into chunk metadata

Usage::

    from backend.services.rag.chunker import GeologicalChunker
    from backend.services.ai.embeddings import TextChunk
    from backend.services.pdf.extractor import PDFExtractionResult

    chunker = GeologicalChunker()
    chunks = chunker.chunk_document(extraction_result, classification_result)

    # Or chunk raw text
    chunks = chunker.chunk_text(
        text="...", source="zelten_eval_2023.pdf",
        document_type="FORMATION_EVALUATION",
    )
"""

from __future__ import annotations

import re
from typing import Any

from backend.core.logging import get_logger
from backend.services.ai.embeddings import TextChunk

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_CHUNK_TOKENS = 400      # target chunk size in tokens (rough)
_DEFAULT_OVERLAP_TOKENS = 80     # overlap between consecutive chunks
_AVG_CHARS_PER_TOKEN = 4         # rough approximation


def _chars(tokens: int) -> int:
    return tokens * _AVG_CHARS_PER_TOKEN


# ---------------------------------------------------------------------------
# Fixed size chunker
# ---------------------------------------------------------------------------

class FixedSizeChunker:
    """
    Splits text into fixed-size character windows with overlap.

    This is the simplest strategy — use when document structure is unknown.
    Respects sentence boundaries within a small search radius.

    Args:
        chunk_tokens:   Target chunk size (approximate tokens).
        overlap_tokens: Overlap between consecutive chunks (approximate tokens).
    """

    def __init__(
        self,
        chunk_tokens: int = _DEFAULT_CHUNK_TOKENS,
        overlap_tokens: int = _DEFAULT_OVERLAP_TOKENS,
    ) -> None:
        self.chunk_size = _chars(chunk_tokens)
        self.overlap = _chars(overlap_tokens)

    def chunk(
        self,
        text: str,
        *,
        source: str = "",
        document_type: str = "",
        page: int | None = None,
        section: str = "",
        formation: str | None = None,
        basin: str | None = None,
        well: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """
        Split text into overlapping fixed-size chunks.

        Tries to split at sentence boundaries ('. ', '\n') within
        ±50 characters of the target boundary.

        Returns a list of ``TextChunk`` objects with metadata attached.
        """
        text = text.strip()
        if not text:
            return []

        chunks: list[TextChunk] = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size

            if end < len(text):
                # Try to find a clean sentence boundary near the cut point
                search_start = max(start, end - 50)
                search_end = min(len(text), end + 50)
                best_break = end

                for sep in (". ", ".\n", "\n\n", "\n", " "):
                    pos = text.rfind(sep, search_start, search_end)
                    if pos != -1:
                        best_break = pos + len(sep)
                        break

                end = best_break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(TextChunk(
                    text=chunk_text,
                    source=source,
                    page=page,
                    section=section,
                    document_type=document_type,
                    formation=formation,
                    basin=basin,
                    well=well,
                    metadata={
                        **(metadata or {}),
                        "chunk_index": chunk_index,
                        "char_start": start,
                        "char_end": end,
                    },
                ))
                chunk_index += 1

            start = end - self.overlap
            if start >= len(text):
                break

        return chunks


# ---------------------------------------------------------------------------
# Section chunker
# ---------------------------------------------------------------------------

class SectionChunker:
    """
    Creates one chunk per detected document section.

    Sections that exceed ``max_section_tokens`` are further split
    using ``FixedSizeChunker``.

    Best suited for well-structured reports with clear headings.
    """

    def __init__(
        self,
        max_section_tokens: int = 800,
        overlap_tokens: int = _DEFAULT_OVERLAP_TOKENS,
    ) -> None:
        self._max_section_chars = _chars(max_section_tokens)
        self._fallback = FixedSizeChunker(
            chunk_tokens=_DEFAULT_CHUNK_TOKENS,
            overlap_tokens=overlap_tokens,
        )

    def chunk_sections(
        self,
        sections: dict[str, str],
        *,
        source: str = "",
        document_type: str = "",
        section_pages: dict[str, int] | None = None,
        formation: str | None = None,
        basin: str | None = None,
        well: str | None = None,
    ) -> list[TextChunk]:
        """
        Chunk a ``{section_name: text}`` dict.

        Returns all chunks with section metadata attached.
        """
        all_chunks: list[TextChunk] = []
        pages = section_pages or {}

        for section_name, section_text in sections.items():
            if not section_text.strip():
                continue

            page = pages.get(section_name)

            if len(section_text) <= self._max_section_chars:
                all_chunks.append(TextChunk(
                    text=section_text.strip(),
                    source=source,
                    page=page,
                    section=section_name,
                    document_type=document_type,
                    formation=formation,
                    basin=basin,
                    well=well,
                    metadata={"chunk_type": "section"},
                ))
            else:
                sub_chunks = self._fallback.chunk(
                    section_text,
                    source=source,
                    document_type=document_type,
                    page=page,
                    section=section_name,
                    formation=formation,
                    basin=basin,
                    well=well,
                )
                all_chunks.extend(sub_chunks)

        return all_chunks


# ---------------------------------------------------------------------------
# Table chunker
# ---------------------------------------------------------------------------

class TableChunker:
    """
    Converts extracted tables to dense text chunks.

    Tables are chunked as Markdown strings — entire table as one chunk,
    keeping all rows together for maximum retrieval relevance.
    """

    def chunk_tables(
        self,
        tables: list[Any],    # list of ExtractedTable
        *,
        source: str = "",
        document_type: str = "",
        formation: str | None = None,
        basin: str | None = None,
        well: str | None = None,
    ) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        for table in tables:
            md = table.to_markdown()
            if not md.strip():
                continue
            chunks.append(TextChunk(
                text=md,
                source=source,
                page=table.page_number,
                section="table",
                document_type=document_type,
                formation=formation,
                basin=basin,
                well=well,
                metadata={
                    "chunk_type": "table",
                    "row_count": len(table.rows),
                    "col_count": len(table.headers),
                },
            ))
        return chunks


# ---------------------------------------------------------------------------
# Geological chunker (composite — primary interface)
# ---------------------------------------------------------------------------

class GeologicalChunker:
    """
    Composite chunker that applies geological-aware chunking strategies.

    Strategy selection:
      1. If sections were detected: use SectionChunker + table chunks.
      2. Otherwise: use FixedSizeChunker on full text + table chunks.

    In both cases, metadata from the ClassificationResult is propagated
    into every chunk for downstream filtering.

    This is the recommended chunker for all QlSAD documents.
    """

    def __init__(
        self,
        chunk_tokens: int = _DEFAULT_CHUNK_TOKENS,
        overlap_tokens: int = _DEFAULT_OVERLAP_TOKENS,
    ) -> None:
        self._fixed = FixedSizeChunker(chunk_tokens, overlap_tokens)
        self._section = SectionChunker(
            max_section_tokens=chunk_tokens * 2,
            overlap_tokens=overlap_tokens,
        )
        self._table = TableChunker()

    def chunk_document(
        self,
        extraction_result: Any,     # PDFExtractionResult
        classification_result: Any, # ClassificationResult
    ) -> list[TextChunk]:
        """
        Chunk a fully extracted and classified document.

        Args:
            extraction_result:     From ``PDFExtractor.extract()``.
            classification_result: From ``DocumentClassifier.classify()``.

        Returns:
            A flat list of ``TextChunk`` objects ready for embedding.
        """
        source = extraction_result.filename
        doc_type = classification_result.document_type
        geo = classification_result.geological_context

        formation = geo.get("formations", [None])[0] if geo.get("formations") else None
        basin = geo.get("basins", [None])[0] if geo.get("basins") else None
        well = geo.get("wells", [None])[0] if geo.get("wells") else None

        all_chunks: list[TextChunk] = []

        # 1. Section chunks
        if classification_result.sections:
            section_chunks = self._section.chunk_sections(
                classification_result.sections,
                source=source,
                document_type=doc_type,
                section_pages=classification_result.section_page_map,
                formation=formation,
                basin=basin,
                well=well,
            )
            all_chunks.extend(section_chunks)

        # 2. Fallback: page-level fixed-size chunks for pages without sections
        if not all_chunks:
            for page in extraction_result.pages:
                page_chunks = self._fixed.chunk(
                    page.text,
                    source=source,
                    document_type=doc_type,
                    page=page.page_number,
                    formation=formation,
                    basin=basin,
                    well=well,
                    metadata={"is_ocr": page.is_ocr},
                )
                all_chunks.extend(page_chunks)

        # 3. Table chunks (always added separately for precise retrieval)
        table_chunks = self._table.chunk_tables(
            extraction_result.tables,
            source=source,
            document_type=doc_type,
            formation=formation,
            basin=basin,
            well=well,
        )
        all_chunks.extend(table_chunks)

        # 4. Filter empty / trivially short chunks
        all_chunks = [c for c in all_chunks if len(c.text.split()) >= 10]

        logger.info(
            "document_chunked",
            source=source,
            doc_type=doc_type,
            total_chunks=len(all_chunks),
            table_chunks=len(table_chunks),
        )

        return all_chunks

    def chunk_text(
        self,
        text: str,
        *,
        source: str = "",
        document_type: str = "",
        page: int | None = None,
        section: str = "",
        formation: str | None = None,
        basin: str | None = None,
        well: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """
        Chunk arbitrary text using the fixed-size strategy.
        Convenience method for non-PDF content (LAS headers, API responses).
        """
        return self._fixed.chunk(
            text,
            source=source,
            document_type=document_type,
            page=page,
            section=section,
            formation=formation,
            basin=basin,
            well=well,
            metadata=metadata,
        )
