-- XYZ System Helpdesk Agent Database Schema
-- Version 1.3 - pgvector based RAG system

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgvector";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";

-- Create schema if not exists
CREATE SCHEMA IF NOT EXISTS rag_helpdesk;

-- Set default schema
SET search_path TO rag_helpdesk, public;

-- =====================================================
-- 1. Manual documents table (FTS + metadata)
-- =====================================================
CREATE TABLE IF NOT EXISTS manual_docs (
    doc_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title VARCHAR(500) NOT NULL,
    section VARCHAR(500),
    page INTEGER,
    version VARCHAR(50),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    
    -- Content fields
    content TEXT NOT NULL,
    tokens TEXT, -- Space-separated morphological tokens for FTS
    chunk_id VARCHAR(100),
    chunk_order INTEGER DEFAULT 0,
    
    -- Metadata
    source_path VARCHAR(1000),
    file_type VARCHAR(50),
    meta JSONB DEFAULT '{}',
    
    -- Status flags
    is_active BOOLEAN DEFAULT true,
    is_deprecated BOOLEAN DEFAULT false,
    
    -- Indexes hints
    CONSTRAINT manual_docs_unique_chunk UNIQUE (source_path, chunk_id)
);

-- FTS index on tokens (using simple configuration for Japanese tokens)
CREATE INDEX idx_manual_docs_fts ON manual_docs 
    USING gin(to_tsvector('simple', COALESCE(tokens, '')));

-- Trigram index for fuzzy matching (optional)
CREATE INDEX idx_manual_docs_content_trgm ON manual_docs 
    USING gin(content gin_trgm_ops);

-- Metadata and filtering indexes
CREATE INDEX idx_manual_docs_version ON manual_docs(version);
CREATE INDEX idx_manual_docs_updated ON manual_docs(updated_at DESC);
CREATE INDEX idx_manual_docs_active ON manual_docs(is_active) WHERE is_active = true;
CREATE INDEX idx_manual_docs_meta ON manual_docs USING gin(meta);

-- =====================================================
-- 2. QA pairs table (Vector search + metadata)
-- =====================================================
CREATE TABLE IF NOT EXISTS qa_pairs (
    qa_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    category VARCHAR(200),
    tags TEXT[], -- Array of tags
    
    -- Concatenated text for embedding
    concat_text TEXT GENERATED ALWAYS AS (
        COALESCE(question, '') || ' ' || COALESCE(answer, '')
    ) STORED,
    
    -- Vector embedding (1536 dimensions for OpenAI ada-002)
    embedding vector(1536),
    
    -- Metadata
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP WITH TIME ZONE,
    resolver_id VARCHAR(100),
    
    -- Source tracking
    source_system VARCHAR(100),
    source_id VARCHAR(200),
    
    -- Status and quality
    is_active BOOLEAN DEFAULT true,
    is_verified BOOLEAN DEFAULT false,
    quality_score DECIMAL(3,2) DEFAULT 0.0,
    usage_count INTEGER DEFAULT 0,
    
    -- Additional metadata
    meta JSONB DEFAULT '{}'
);

-- IVFFLAT index for vector similarity search
-- Note: Lists should be created after initial data load
-- CREATE INDEX idx_qa_pairs_embedding ON qa_pairs 
--     USING ivfflat (embedding vector_cosine_ops)
--     WITH (lists = 100);

-- For initial development, use standard index
CREATE INDEX idx_qa_pairs_embedding ON qa_pairs 
    USING hnsw (embedding vector_cosine_ops);

-- Metadata indexes
CREATE INDEX idx_qa_pairs_category ON qa_pairs(category);
CREATE INDEX idx_qa_pairs_tags ON qa_pairs USING gin(tags);
CREATE INDEX idx_qa_pairs_updated ON qa_pairs(updated_at DESC);
CREATE INDEX idx_qa_pairs_active ON qa_pairs(is_active) WHERE is_active = true;
CREATE INDEX idx_qa_pairs_meta ON qa_pairs USING gin(meta);

-- =====================================================
-- 3. Search history and feedback
-- =====================================================
CREATE TABLE IF NOT EXISTS search_history (
    search_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id UUID NOT NULL,
    query_text TEXT NOT NULL,
    search_type VARCHAR(50), -- 'fts', 'vector', 'hybrid'
    
    -- Search results
    fts_results JSONB DEFAULT '[]',
    vector_results JSONB DEFAULT '[]',
    rrf_results JSONB DEFAULT '[]',
    selected_docs UUID[], -- Array of selected doc/qa ids
    
    -- Response
    generated_answer TEXT,
    citations JSONB DEFAULT '[]',
    confidence_score DECIMAL(3,2),
    
    -- Reflection/retry info
    reflection_count INTEGER DEFAULT 0,
    reflection_notes TEXT,
    
    -- Timestamps
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    response_time_ms INTEGER,
    
    -- User feedback
    feedback_rating INTEGER CHECK (feedback_rating BETWEEN 1 AND 5),
    feedback_text TEXT,
    is_helpful BOOLEAN
);

CREATE INDEX idx_search_history_session ON search_history(session_id);
CREATE INDEX idx_search_history_created ON search_history(created_at DESC);
CREATE INDEX idx_search_history_feedback ON search_history(feedback_rating) 
    WHERE feedback_rating IS NOT NULL;

-- =====================================================
-- 4. Ingestion logs
-- =====================================================
CREATE TABLE IF NOT EXISTS ingestion_logs (
    log_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    batch_id UUID NOT NULL,
    file_path VARCHAR(1000),
    file_type VARCHAR(50),
    
    -- Statistics
    total_chunks INTEGER DEFAULT 0,
    processed_chunks INTEGER DEFAULT 0,
    failed_chunks INTEGER DEFAULT 0,
    
    -- Vector stats
    vectors_created INTEGER DEFAULT 0,
    vectors_updated INTEGER DEFAULT 0,
    
    -- FTS stats
    tokens_processed INTEGER DEFAULT 0,
    unique_tokens INTEGER DEFAULT 0,
    
    -- Status
    status VARCHAR(50) DEFAULT 'pending', -- pending, processing, completed, failed
    error_message TEXT,
    
    -- Timestamps
    started_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP WITH TIME ZONE,
    duration_seconds INTEGER
);

CREATE INDEX idx_ingestion_logs_batch ON ingestion_logs(batch_id);
CREATE INDEX idx_ingestion_logs_status ON ingestion_logs(status);
CREATE INDEX idx_ingestion_logs_started ON ingestion_logs(started_at DESC);

-- =====================================================
-- 5. System configuration (key-value store)
-- =====================================================
CREATE TABLE IF NOT EXISTS system_config (
    config_key VARCHAR(200) PRIMARY KEY,
    config_value TEXT,
    config_type VARCHAR(50), -- 'string', 'number', 'json', 'boolean'
    description TEXT,
    is_sensitive BOOLEAN DEFAULT false,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_by VARCHAR(100)
);

-- Insert default configurations
INSERT INTO system_config (config_key, config_value, config_type, description) VALUES
    ('rag.top_k', '3', 'number', 'Number of top results to retrieve'),
    ('rag.rrf_k', '60', 'number', 'RRF ranking constant'),
    ('llm.max_retries', '3', 'number', 'Maximum reflection retries'),
    ('llm.temperature', '0.3', 'number', 'LLM temperature setting'),
    ('index.ivfflat_lists', '100', 'number', 'IVFFLAT index lists parameter'),
    ('system.maintenance_mode', 'false', 'boolean', 'System maintenance flag')
ON CONFLICT (config_key) DO NOTHING;

-- =====================================================
-- 6. Helper functions
-- =====================================================

-- Function to update timestamps
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Apply update trigger to relevant tables
CREATE TRIGGER update_manual_docs_updated_at BEFORE UPDATE
    ON manual_docs FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_qa_pairs_updated_at BEFORE UPDATE
    ON qa_pairs FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Function for RRF score calculation
CREATE OR REPLACE FUNCTION calculate_rrf_score(
    fts_rank INTEGER,
    vector_rank INTEGER,
    k INTEGER DEFAULT 60
) RETURNS DECIMAL AS $$
BEGIN
    RETURN (1.0 / (k + COALESCE(fts_rank, 1000))) + 
           (1.0 / (k + COALESCE(vector_rank, 1000)));
END;
$$ LANGUAGE plpgsql IMMUTABLE;

-- =====================================================
-- 7. Views for monitoring
-- =====================================================

-- Active documents view
CREATE OR REPLACE VIEW v_active_documents AS
SELECT 
    doc_id,
    title,
    section,
    version,
    updated_at,
    source_path,
    char_length(content) as content_length,
    array_length(string_to_array(tokens, ' '), 1) as token_count
FROM manual_docs
WHERE is_active = true AND is_deprecated = false
ORDER BY updated_at DESC;

-- QA statistics view
CREATE OR REPLACE VIEW v_qa_statistics AS
SELECT 
    category,
    COUNT(*) as total_qa,
    COUNT(*) FILTER (WHERE is_verified = true) as verified_qa,
    AVG(quality_score) as avg_quality,
    SUM(usage_count) as total_usage,
    MAX(updated_at) as last_updated
FROM qa_pairs
WHERE is_active = true
GROUP BY category;

-- Search performance view
CREATE OR REPLACE VIEW v_search_performance AS
SELECT 
    DATE(created_at) as search_date,
    COUNT(*) as total_searches,
    AVG(response_time_ms) as avg_response_ms,
    AVG(confidence_score) as avg_confidence,
    COUNT(*) FILTER (WHERE feedback_rating >= 4) as positive_feedback,
    COUNT(*) FILTER (WHERE feedback_rating <= 2) as negative_feedback,
    AVG(reflection_count) as avg_reflections
FROM search_history
GROUP BY DATE(created_at)
ORDER BY search_date DESC;

-- =====================================================
-- 8. Permissions (adjust as needed)
-- =====================================================
-- GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA rag_helpdesk TO rag_app_user;
-- GRANT USAGE ON SCHEMA rag_helpdesk TO rag_app_user;
-- GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA rag_helpdesk TO rag_app_user;