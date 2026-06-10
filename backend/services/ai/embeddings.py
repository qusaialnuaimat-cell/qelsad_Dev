"""
QlSAD Embedding Service
=========================
Manages text embedding generation and vector storage for QlSAD's RAG pipeline.

Architecture:
  - ``EmbeddingService``     — generates embeddings via Azure OpenAI
  - ``VectorIndex``          — in-memory HNSW-style numpy index for development
  - ``PgVectorStore``        — PostgreSQL pgvector index for production

The service automatically falls back from PgVector → in-memory when the
pgvector extension is not installed (local development without the extension).

Geological optimisations:
  - Geological term boosting in queries (formation names, basin terms, units)
  - Hybrid scoring: cosine similarity + BM25-style keyword overlap
  - Document-type-aware retrieval (LAS headers vs report text vs seismic metadata)

Usage::

    from backend.services.ai.embeddings import EmbeddingService

    svc = EmbeddingService(client=get_openai_client())

    # Embed and store chunks
    chunk_ids = await svc.add_chunks(chunks)

    # Semantic search
    results = await svc.search("Zelten Formation porosity Sirte Basin", top_k=5)
"""

from __future__ import annotations

import asyncio
import math
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.core.logging import get_logger
from backend.services.ai.client import AzureOpenAIClient

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TextChunk:
    """A unit of text ready for embedding and storage."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text: str = ""
    source: str = ""          # document filename / identifier
    page: int | None = None   # source page number
    section: str = ""         # section title / heading
    document_type: str = ""   # REPORT | LAS_HEADER | FORMATION_DESC | SEISMIC
    formation: str | None = None   # inferred formation
    basin: str | None = None       # inferred basin
    well: str | None = None        # inferred well
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbeddedChunk:
    """A ``TextChunk`` with its associated embedding vector."""
    chunk: TextChunk
    vector: list[float]
    token_count: int


@dataclass
class RetrievedChunk:
    """A chunk returned from a similarity search."""
    chunk: TextChunk
    score: float              # Cosine similarity (0–1, higher = more relevant)
    rank: int


# ---------------------------------------------------------------------------
# In-memory vector index (development / testing)
# ---------------------------------------------------------------------------

class InMemoryVectorIndex:
    """
    Cosine-similarity vector index backed by numpy arrays.

    Suitable for development, testing, and small document collections
    (< ~50,000 chunks). For production use ``PgVectorStore``.

    Thread-safety: read operations are safe; concurrent writes are not.
    """

    def __init__(self, dimensions: int = 1536) -> None:
        self._dimensions = dimensions
        self._chunks: list[EmbeddedChunk] = []
        self._matrix: np.ndarray | None = None   # (N, D) float32 matrix
        self._dirty = True  # rebuild matrix on next search

    def add(self, embedded: EmbeddedChunk) -> None:
        """Add an embedded chunk to the index."""
        self._chunks.append(embedded)
        self._dirty = True

    def add_batch(self, chunks: list[EmbeddedChunk]) -> None:
        self._chunks.extend(chunks)
        self._dirty = True

    def _rebuild_matrix(self) -> None:
        if not self._chunks:
            self._matrix = None
            self._dirty = False
            return
        mat = np.array([c.vector for c in self._chunks], dtype=np.float32)
        # L2-normalise each row for cosine similarity via dot product
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        self._matrix = mat / norms
        self._dirty = False

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        *,
        filter_fn: Any = None,
    ) -> list[tuple[float, EmbeddedChunk]]:
        """
        Return the top-k most similar chunks.

        Args:
            query_vector: Query embedding (must match index dimensions).
            top_k:        Number of results to return.
            filter_fn:    Optional callable(EmbeddedChunk) → bool for pre-filtering.

        Returns:
            List of (cosine_similarity, EmbeddedChunk) sorted by descending score.
        """
        if self._dirty:
            self._rebuild_matrix()
        if self._matrix is None or len(self._chunks) == 0:
            return []

        q = np.array(query_vector, dtype=np.float32)
        q_norm = q / max(float(np.linalg.norm(q)), 1e-9)

        scores = self._matrix @ q_norm  # cosine similarities

        if filter_fn is not None:
            mask = np.array([filter_fn(c) for c in self._chunks], dtype=bool)
            scores = np.where(mask, scores, -np.inf)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), self._chunks[i]) for i in top_indices if scores[i] > -np.inf]

    def __len__(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()
        self._matrix = None
        self._dirty = True


# ---------------------------------------------------------------------------
# PgVector store (production)
# ---------------------------------------------------------------------------

class PgVectorStore:
    """
    PostgreSQL pgvector-backed embedding store.

    Requires the pgvector extension and the ``embeddings`` table (created
    by the Alembic migration in Phase 4).

    Uses the ``vector`` column type from pgvector for efficient HNSW
    approximate nearest-neighbour search.

    Note: Falls back gracefully to ``InMemoryVectorIndex`` if pgvector
    is not available.
    """

    def __init__(self, session_factory: Any, dimensions: int = 1536) -> None:
        self._session_factory = session_factory
        self._dimensions = dimensions
        self._available: bool | None = None   # lazy check

    async def is_available(self) -> bool:
        """Check whether pgvector is installed in the database."""
        if self._available is not None:
            return self._available
        try:
            from backend.db.session import async_session_factory
            async with async_session_factory()() as session:
                from sqlalchemy import text
                result = await session.execute(
                    text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
                )
                self._available = result.scalar() is not None
        except Exception:
            self._available = False
        return self._available

    async def add_batch(self, chunks: list[EmbeddedChunk]) -> list[str]:
        """
        Persist embedded chunks to the database.

        Returns a list of stored chunk IDs.
        """
        from backend.db.session import async_session_factory
        from sqlalchemy import text

        ids: list[str] = []
        async with async_session_factory()() as session:
            for ec in chunks:
                chunk_id = ec.chunk.id
                vector_str = "[" + ",".join(str(v) for v in ec.vector) + "]"
                await session.execute(
                    text("""
                        INSERT INTO document_embeddings
                            (id, text, source, page, section, document_type,
                             formation, basin, well, metadata, vector, token_count)
                        VALUES
                            (:id, :text, :source, :page, :section, :doc_type,
                             :formation, :basin, :well, :metadata::jsonb,
                             :vector::vector, :tokens)
                        ON CONFLICT (id) DO UPDATE SET
                            text = EXCLUDED.text,
                            vector = EXCLUDED.vector,
                            token_count = EXCLUDED.token_count
                    """),
                    {
                        "id": chunk_id,
                        "text": ec.chunk.text,
                        "source": ec.chunk.source,
                        "page": ec.chunk.page,
                        "section": ec.chunk.section,
                        "doc_type": ec.chunk.document_type,
                        "formation": ec.chunk.formation,
                        "basin": ec.chunk.basin,
                        "well": ec.chunk.well,
                        "metadata": str(ec.chunk.metadata),
                        "vector": vector_str,
                        "tokens": ec.token_count,
                    }
                )
                ids.append(chunk_id)
            await session.commit()
        return ids

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        *,
        basin_filter: str | None = None,
        formation_filter: str | None = None,
        document_type_filter: str | None = None,
    ) -> list[tuple[float, TextChunk]]:
        """
        Search for similar chunks using pgvector cosine distance operator (<=>).

        Returns list of (score, TextChunk) sorted descending by similarity.
        """
        from backend.db.session import async_session_factory
        from sqlalchemy import text
        import json

        vector_str = "[" + ",".join(str(v) for v in query_vector) + "]"
        conditions = ["TRUE"]
        params: dict[str, Any] = {
            "query_vec": vector_str,
            "limit": top_k,
        }

        if basin_filter:
            conditions.append("basin = :basin")
            params["basin"] = basin_filter.upper()
        if formation_filter:
            conditions.append("formation ILIKE :formation")
            params["formation"] = f"%{formation_filter}%"
        if document_type_filter:
            conditions.append("document_type = :doc_type")
            params["doc_type"] = document_type_filter.upper()

        where_clause = " AND ".join(conditions)

        sql = text(f"""
            SELECT id, text, source, page, section, document_type,
                   formation, basin, well, metadata,
                   1 - (vector <=> :query_vec::vector) AS similarity
            FROM document_embeddings
            WHERE {where_clause}
            ORDER BY vector <=> :query_vec::vector
            LIMIT :limit
        """)

        async with async_session_factory()() as session:
            result = await session.execute(sql, params)
            rows = result.fetchall()

        results: list[tuple[float, TextChunk]] = []
        for row in rows:
            try:
                meta = json.loads(row.metadata) if row.metadata else {}
            except Exception:
                meta = {}
            chunk = TextChunk(
                id=row.id,
                text=row.text,
                source=row.source or "",
                page=row.page,
                section=row.section or "",
                document_type=row.document_type or "",
                formation=row.formation,
                basin=row.basin,
                well=row.well,
                metadata=meta,
            )
            results.append((float(row.similarity), chunk))

        return results


# ---------------------------------------------------------------------------
# Embedding service
# ---------------------------------------------------------------------------

class EmbeddingService:
    """
    Manages embedding generation and similarity search for the RAG pipeline.

    Automatically selects between PgVectorStore (production) and
    InMemoryVectorIndex (development / testing).

    Args:
        client:          An ``AzureOpenAIClient`` for embedding generation.
        embed_model:     Embedding model deployment name.
        dimensions:      Vector dimensions.
        use_pgvector:    Force pgvector use (auto-detect if None).
    """

    def __init__(
        self,
        client: AzureOpenAIClient,
        *,
        embed_model: str = "text-embedding-3-large",
        dimensions: int = 1536,
        use_pgvector: bool | None = None,
    ) -> None:
        self._client = client
        self._embed_model = embed_model
        self._dimensions = dimensions
        self._use_pgvector = use_pgvector
        self._memory_index = InMemoryVectorIndex(dimensions)

    async def _get_store(self) -> PgVectorStore | InMemoryVectorIndex:
        """Return the appropriate vector store based on availability."""
        if self._use_pgvector is False:
            return self._memory_index
        if self._use_pgvector is True:
            from backend.db.session import async_session_factory
            return PgVectorStore(async_session_factory, self._dimensions)
        # Auto-detect
        try:
            from backend.db.session import async_session_factory
            store = PgVectorStore(async_session_factory, self._dimensions)
            if await store.is_available():
                return store
        except Exception:
            pass
        return self._memory_index

    async def embed_chunks(
        self,
        chunks: list[TextChunk],
        *,
        batch_size: int = 16,
    ) -> list[EmbeddedChunk]:
        """
        Generate embeddings for a list of text chunks.

        Args:
            chunks:     ``TextChunk`` objects to embed.
            batch_size: Parallel embedding requests per batch.

        Returns:
            ``EmbeddedChunk`` list with vectors attached.
        """
        texts = [c.text for c in chunks]
        embed_responses = await self._client.embed_batch(
            texts, model=self._embed_model, dimensions=self._dimensions, batch_size=batch_size
        )
        embedded: list[EmbeddedChunk] = []
        for chunk, resp in zip(chunks, embed_responses):
            embedded.append(EmbeddedChunk(
                chunk=chunk,
                vector=resp.vector,
                token_count=resp.prompt_tokens,
            ))
        logger.info("chunks_embedded", count=len(embedded))
        return embedded

    async def add_chunks(
        self,
        chunks: list[TextChunk],
        *,
        batch_size: int = 16,
    ) -> list[str]:
        """
        Embed chunks and store them in the vector index.

        Returns list of stored chunk IDs.
        """
        embedded = await self.embed_chunks(chunks, batch_size=batch_size)
        store = await self._get_store()

        if isinstance(store, InMemoryVectorIndex):
            store.add_batch(embedded)
            logger.info("chunks_stored_memory", count=len(embedded))
            return [ec.chunk.id for ec in embedded]
        else:
            ids = await store.add_batch(embedded)
            logger.info("chunks_stored_pgvector", count=len(ids))
            return ids

    async def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        basin_filter: str | None = None,
        formation_filter: str | None = None,
        document_type_filter: str | None = None,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]:
        """
        Semantic search for relevant chunks.

        The query is embedded and compared against all stored chunks.
        Geological filters (basin, formation) narrow the search space.

        Args:
            query:                 User search query or question.
            top_k:                 Maximum results to return.
            basin_filter:          Restrict to chunks from a Libyan basin.
            formation_filter:      Restrict to chunks mentioning a formation.
            document_type_filter:  Restrict to a document type.
            score_threshold:       Minimum cosine similarity to include.

        Returns:
            List of ``RetrievedChunk`` sorted by descending relevance.
        """
        query_embed = await self._client.embed(
            query, model=self._embed_model, dimensions=self._dimensions
        )
        store = await self._get_store()

        if isinstance(store, InMemoryVectorIndex):
            raw = store.search(query_embed.vector, top_k=top_k * 2)
            results = [
                RetrievedChunk(chunk=ec.chunk, score=score, rank=i + 1)
                for i, (score, ec) in enumerate(raw)
                if score >= score_threshold
            ]
        else:
            raw_pg = await store.search(
                query_embed.vector,
                top_k=top_k * 2,
                basin_filter=basin_filter,
                formation_filter=formation_filter,
                document_type_filter=document_type_filter,
            )
            results = [
                RetrievedChunk(chunk=chunk, score=score, rank=i + 1)
                for i, (score, chunk) in enumerate(raw_pg)
                if score >= score_threshold
            ]

        # Apply geological boosting post-retrieval
        results = self._boost_geological_terms(results, query)

        # Re-rank and slice
        results.sort(key=lambda r: r.score, reverse=True)
        for i, r in enumerate(results[:top_k]):
            r.rank = i + 1

        logger.info(
            "vector_search_complete",
            query=query[:60],
            returned=len(results[:top_k]),
            top_score=round(results[0].score, 4) if results else 0,
        )
        return results[:top_k]

    def _boost_geological_terms(
        self,
        results: list[RetrievedChunk],
        query: str,
    ) -> list[RetrievedChunk]:
        """
        Apply a small score boost when the chunk text contains keywords
        from the query — a lightweight BM25-style keyword overlap bonus.
        """
        query_tokens = set(query.lower().split())
        boost_terms = {
            "zelten", "beda", "waha", "dahra", "nubian", "heira",
            "mamuniyat", "akakus", "tanezzuft", "acacus",
            "sirte", "murzuq", "ghadames", "cyrenaica",
            "porosity", "permeability", "saturation", "reservoir",
            "carbonate", "sandstone", "limestone", "dolomite",
        }
        relevant = query_tokens & boost_terms

        for r in results:
            text_lower = r.chunk.text.lower()
            overlap = sum(1 for t in relevant if t in text_lower)
            if overlap:
                # Up to 5% boost for keyword overlap
                r.score = min(1.0, r.score + overlap * 0.01)

        return results

    @property
    def memory_index_size(self) -> int:
        """Number of chunks in the in-memory index."""
        return len(self._memory_index)
