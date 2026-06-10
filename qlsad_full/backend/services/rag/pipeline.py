"""
QlSAD RAG Pipeline
====================
End-to-end Retrieval-Augmented Generation pipeline for geological documents.

Pipeline stages:
  INGESTION:
    1. PDF extraction        (PDFExtractor)
    2. Document classification (DocumentClassifier)
    3. Text chunking         (GeologicalChunker)
    4. Embedding generation  (EmbeddingService)
    5. Vector storage        (PgVectorStore / InMemoryVectorIndex)

  RETRIEVAL + GENERATION:
    1. Query embedding
    2. Vector similarity search
    3. Hybrid re-ranking (cosine + keyword overlap)
    4. Context assembly with citation tracking
    5. LLM answer generation with retrieved context

Supports:
  - Single document ingestion
  - Bulk document ingestion from SharePoint
  - Conversational Q&A with chat history
  - Streaming answers for real-time UI
  - Source attribution and confidence scoring

Usage::

    from backend.services.rag.pipeline import RAGPipeline

    pipeline = RAGPipeline(
        openai_client=get_openai_client(),
        embedding_svc=EmbeddingService(client=get_openai_client()),
    )

    # Ingest a document
    result = await pipeline.ingest_pdf(pdf_bytes, filename="zelten_2023.pdf")
    print(f"Indexed {result.chunks_stored} chunks")

    # Ask a question
    answer = await pipeline.ask(
        "What is the average porosity in the Zelten Formation?",
        basin_filter="SIRTE",
    )
    print(answer.text)
    print(answer.sources)
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from backend.core.exceptions import AIServiceError
from backend.core.logging import get_logger
from backend.services.ai.client import AzureOpenAIClient
from backend.services.ai.embeddings import EmbeddingService, RetrievedChunk
from backend.services.ai.prompts import (
    SYSTEM_RAG_ASSISTANT,
    build_rag_prompt,
)
from backend.services.pdf.classifier import DocumentClassifier
from backend.services.pdf.extractor import PDFExtractor
from backend.services.rag.chunker import GeologicalChunker

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class IngestionResult:
    """Result of a document ingestion pipeline run."""
    filename: str
    document_type: str
    page_count: int
    chunks_stored: int
    tables_extracted: int
    ocr_pages: list[int]
    geological_context: dict[str, Any]
    classification_confidence: float
    warnings: list[str]


@dataclass
class RAGAnswer:
    """Answer produced by the RAG pipeline."""
    text: str
    sources: list[dict[str, Any]]       # [{source, page, section, score}]
    retrieved_count: int
    prompt_tokens: int
    completion_tokens: int
    model: str
    latency_s: float
    context_chunks: list[RetrievedChunk]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "sources": self.sources,
            "retrieved_count": self.retrieved_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "model": self.model,
            "latency_s": self.latency_s,
        }


@dataclass
class ConversationTurn:
    """A single turn in a RAG conversation."""
    role: str    # user | assistant
    content: str
    sources: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class RAGPipeline:
    """
    Full RAG pipeline for geological document intelligence.

    Args:
        openai_client:   ``AzureOpenAIClient`` for chat + embeddings.
        embedding_svc:   ``EmbeddingService`` for storage and retrieval.
        top_k:           Number of chunks to retrieve per query.
        min_score:       Minimum similarity threshold for retrieval.
    """

    def __init__(
        self,
        openai_client: AzureOpenAIClient,
        embedding_svc: EmbeddingService,
        *,
        top_k: int = 8,
        min_score: float = 0.35,
    ) -> None:
        self._client = openai_client
        self._embedding_svc = embedding_svc
        self._extractor = PDFExtractor()
        self._classifier = DocumentClassifier()
        self._chunker = GeologicalChunker()
        self._top_k = top_k
        self._min_score = min_score

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    async def ingest_pdf(
        self,
        content: bytes,
        *,
        filename: str = "document.pdf",
        max_pages: int | None = None,
    ) -> IngestionResult:
        """
        Full ingestion pipeline: extract → classify → chunk → embed → store.

        Args:
            content:   Raw PDF bytes.
            filename:  Document filename (used as source label in chunks).
            max_pages: Limit to first N pages (None = all).

        Returns:
            An ``IngestionResult`` summarising what was indexed.
        """
        logger.info("rag_ingestion_start", filename=filename)

        # Stage 1: Extract
        extraction = self._extractor.extract(
            content,
            filename=filename,
            max_pages=max_pages,
        )

        # Stage 2: Classify
        classification = self._classifier.classify(extraction)

        # Stage 3: Chunk
        chunks = self._chunker.chunk_document(extraction, classification)

        if not chunks:
            logger.warning("rag_no_chunks_produced", filename=filename)
            return IngestionResult(
                filename=filename,
                document_type=classification.document_type,
                page_count=extraction.page_count,
                chunks_stored=0,
                tables_extracted=len(extraction.tables),
                ocr_pages=extraction.ocr_pages,
                geological_context=classification.geological_context,
                classification_confidence=classification.confidence,
                warnings=["No text chunks produced from this document."] + extraction.warnings,
            )

        # Stage 4+5: Embed and store
        chunk_ids = await self._embedding_svc.add_chunks(chunks)

        logger.info(
            "rag_ingestion_complete",
            filename=filename,
            doc_type=classification.document_type,
            chunks=len(chunk_ids),
        )

        return IngestionResult(
            filename=filename,
            document_type=classification.document_type,
            page_count=extraction.page_count,
            chunks_stored=len(chunk_ids),
            tables_extracted=len(extraction.tables),
            ocr_pages=extraction.ocr_pages,
            geological_context=classification.geological_context,
            classification_confidence=classification.confidence,
            warnings=extraction.warnings,
        )

    async def ingest_text(
        self,
        text: str,
        *,
        source: str = "manual_input",
        document_type: str = "UNKNOWN",
        formation: str | None = None,
        basin: str | None = None,
        well: str | None = None,
    ) -> int:
        """
        Ingest arbitrary text (LAS headers, manual entries, report snippets).

        Returns:
            Number of chunks stored.
        """
        chunks = self._chunker.chunk_text(
            text,
            source=source,
            document_type=document_type,
            formation=formation,
            basin=basin,
            well=well,
        )
        if not chunks:
            return 0
        ids = await self._embedding_svc.add_chunks(chunks)
        return len(ids)

    # ------------------------------------------------------------------
    # Q&A
    # ------------------------------------------------------------------

    async def ask(
        self,
        question: str,
        *,
        basin_filter: str | None = None,
        formation_filter: str | None = None,
        document_type_filter: str | None = None,
        chat_history: list[ConversationTurn] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> RAGAnswer:
        """
        Answer a geological question using retrieved document context.

        Steps:
          1. Retrieve top-k relevant chunks via semantic search.
          2. Assemble context with source attribution.
          3. Build RAG prompt with history.
          4. Call Azure OpenAI for the answer.
          5. Return answer with source citations.

        Args:
            question:              The user's question.
            basin_filter:          Restrict retrieval to a Libyan basin.
            formation_filter:      Restrict retrieval to a formation.
            document_type_filter:  Restrict retrieval to a document type.
            chat_history:          Previous conversation turns for context.
            temperature:           LLM sampling temperature.
            max_tokens:            Maximum answer length.

        Returns:
            A ``RAGAnswer`` with text, sources, and usage statistics.
        """
        logger.info("rag_question", question=question[:100])

        # 1. Retrieve
        retrieved = await self._embedding_svc.search(
            question,
            top_k=self._top_k,
            basin_filter=basin_filter,
            formation_filter=formation_filter,
            document_type_filter=document_type_filter,
            score_threshold=self._min_score,
        )

        if not retrieved:
            logger.warning("rag_no_context_retrieved", question=question[:60])
            # Still answer but without context
            fallback_response = await self._client.chat(
                messages=[{"role": "user", "content": question}],
                system=SYSTEM_RAG_ASSISTANT + "\n\nNote: No relevant documents were found in the knowledge base. Answer from general knowledge only, and state this clearly.",
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return RAGAnswer(
                text=fallback_response.content,
                sources=[],
                retrieved_count=0,
                prompt_tokens=fallback_response.prompt_tokens,
                completion_tokens=fallback_response.completion_tokens,
                model=fallback_response.model,
                latency_s=fallback_response.latency_s,
                context_chunks=[],
            )

        # 2. Build context dicts for prompt
        context_dicts = [
            {
                "text": r.chunk.text,
                "source": r.chunk.source,
                "page": r.chunk.page,
                "section": r.chunk.section,
                "score": round(r.score, 4),
            }
            for r in retrieved
        ]

        # 3. Build RAG user prompt
        rag_user_prompt = build_rag_prompt(question, context_dicts)

        # 4. Build messages with optional history
        messages: list[dict[str, str]] = []
        for turn in (chat_history or []):
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": rag_user_prompt})

        # 5. Generate answer
        response = await self._client.chat(
            messages,
            system=SYSTEM_RAG_ASSISTANT,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # 6. Build source list
        sources = [
            {
                "source": r.chunk.source,
                "page": r.chunk.page,
                "section": r.chunk.section,
                "formation": r.chunk.formation,
                "basin": r.chunk.basin,
                "score": round(r.score, 4),
                "rank": r.rank,
            }
            for r in retrieved
        ]

        logger.info(
            "rag_answer_generated",
            question=question[:60],
            retrieved=len(retrieved),
            tokens=response.total_tokens,
        )

        return RAGAnswer(
            text=response.content,
            sources=sources,
            retrieved_count=len(retrieved),
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            model=response.model,
            latency_s=response.latency_s,
            context_chunks=retrieved,
        )

    async def ask_stream(
        self,
        question: str,
        *,
        basin_filter: str | None = None,
        formation_filter: str | None = None,
        chat_history: list[ConversationTurn] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> AsyncGenerator[str, None]:
        """
        Streaming version of ``ask()``.

        Yields:
            String content delta fragments for real-time streaming to the UI.
        """
        retrieved = await self._embedding_svc.search(
            question,
            top_k=self._top_k,
            basin_filter=basin_filter,
            score_threshold=self._min_score,
        )

        context_dicts = [
            {
                "text": r.chunk.text,
                "source": r.chunk.source,
                "page": r.chunk.page,
                "section": r.chunk.section,
            }
            for r in retrieved
        ]
        rag_user_prompt = build_rag_prompt(question, context_dicts)

        messages: list[dict[str, str]] = []
        for turn in (chat_history or []):
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": rag_user_prompt})

        async for chunk in self._client.chat_stream(
            messages,
            system=SYSTEM_RAG_ASSISTANT,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            yield chunk
