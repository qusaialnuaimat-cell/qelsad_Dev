-- QlSAD pgvector setup
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS btree_gin;
ALTER DATABASE qlsad SET search_path TO public;

-- Embeddings table with pgvector column
CREATE TABLE IF NOT EXISTS document_embeddings (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    source VARCHAR(512),
    page INTEGER,
    section VARCHAR(256),
    document_type VARCHAR(64),
    formation VARCHAR(128),
    basin VARCHAR(64),
    well VARCHAR(128),
    metadata TEXT,
    token_count INTEGER DEFAULT 0,
    vector vector(1536),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_embeddings_vector ON document_embeddings USING hnsw (vector vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_embeddings_basin ON document_embeddings (basin);
CREATE INDEX IF NOT EXISTS idx_embeddings_formation ON document_embeddings (formation);
CREATE INDEX IF NOT EXISTS idx_embeddings_doc_type ON document_embeddings (document_type);
CREATE INDEX IF NOT EXISTS idx_embeddings_source ON document_embeddings (source);
