-- XYZ System Helpdesk Agent Database Schema (without pgvector)
-- For testing environments without pgvector extension
-- Version: 1.0

-- Create schema
CREATE SCHEMA IF NOT EXISTS rag_helpdesk;

-- Manual documents table
CREATE TABLE IF NOT EXISTS rag_helpdesk.manual_docs (
    doc_id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    title VARCHAR(500) NOT NULL,
    section VARCHAR(500),
    page INTEGER,
    version VARCHAR(50),
    updated_at TIMESTAMP,
    
    -- Content fields
    content TEXT NOT NULL,
    tokens TEXT,  -- Tokenized text for FTS
    chunk_id UUID,
    chunk_order INTEGER,
    
    -- Metadata
    source_path VARCHAR(1000),
    file_type VARCHAR(20),
    meta JSONB DEFAULT '{}',
    
    -- Status flags
    is_active BOOLEAN DEFAULT true,
    is_deprecated BOOLEAN DEFAULT false,
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Unique constraint for ON CONFLICT
    UNIQUE(source_path, chunk_id)
);

-- QA pairs table (simplified without vector)
CREATE TABLE IF NOT EXISTS rag_helpdesk.qa_pairs (
    qa_id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    
    -- Core QA fields
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    category VARCHAR(100),
    tags TEXT[],
    
    -- Generated fields (embedding stored as JSON for compatibility)
    concat_text TEXT GENERATED ALWAYS AS (question || ' ' || answer) STORED,
    embedding_json JSONB,  -- Store embedding as JSON instead of vector
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Source tracking
    source_system VARCHAR(100),
    source_id VARCHAR(255),
    
    -- Status and quality
    is_active BOOLEAN DEFAULT true,
    is_verified BOOLEAN DEFAULT false,
    quality_score NUMERIC(3,2) DEFAULT 0.0,
    usage_count INTEGER DEFAULT 0,
    
    -- Additional metadata
    meta JSONB DEFAULT '{}',
    
    -- Unique constraint for ON CONFLICT
    UNIQUE(source_system, source_id)
);

-- Search history table
CREATE TABLE IF NOT EXISTS rag_helpdesk.search_history (
    search_id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    session_id UUID,
    
    -- Query information
    query_text TEXT NOT NULL,
    search_type VARCHAR(20),  -- 'hybrid', 'fts', 'vector'
    
    -- Results tracking
    fts_results JSONB,
    vector_results JSONB,
    rrf_results JSONB,
    selected_docs UUID[],
    
    -- Generated answer
    generated_answer TEXT,
    citations JSONB,
    confidence_score NUMERIC(3,2),
    
    -- Reflection tracking
    reflection_count INTEGER DEFAULT 0,
    reflection_notes TEXT,
    
    -- Performance metrics
    response_time_ms INTEGER,
    
    -- Feedback
    feedback_rating INTEGER,
    feedback_text TEXT,
    is_helpful BOOLEAN,
    
    -- Timestamp
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Ingestion logs table
CREATE TABLE IF NOT EXISTS rag_helpdesk.ingestion_logs (
    ingestion_id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    
    -- Ingestion details
    file_path VARCHAR(1000),
    file_type VARCHAR(20),
    doc_type VARCHAR(20),  -- 'manual' or 'qa'
    
    -- Processing stats
    total_chunks INTEGER,
    processed_chunks INTEGER,
    failed_chunks INTEGER,
    
    -- Status
    status VARCHAR(20),  -- 'pending', 'processing', 'completed', 'failed'
    error_message TEXT,
    
    -- Performance
    processing_time_ms INTEGER,
    
    -- Timestamps
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP
);

-- System configuration table
CREATE TABLE IF NOT EXISTS rag_helpdesk.system_config (
    config_key VARCHAR(100) PRIMARY KEY,
    config_value JSONB NOT NULL,
    description TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create FTS indexes
CREATE INDEX IF NOT EXISTS idx_manual_docs_fts 
ON rag_helpdesk.manual_docs USING GIN(to_tsvector('simple', tokens));

CREATE INDEX IF NOT EXISTS idx_qa_pairs_fts 
ON rag_helpdesk.qa_pairs USING GIN(to_tsvector('simple', concat_text));

-- Create B-tree indexes for efficient filtering
CREATE INDEX IF NOT EXISTS idx_manual_docs_version 
ON rag_helpdesk.manual_docs(version, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_manual_docs_active 
ON rag_helpdesk.manual_docs(is_active, is_deprecated);

CREATE INDEX IF NOT EXISTS idx_qa_pairs_category 
ON rag_helpdesk.qa_pairs(category);

CREATE INDEX IF NOT EXISTS idx_qa_pairs_tags 
ON rag_helpdesk.qa_pairs USING GIN(tags);

CREATE INDEX IF NOT EXISTS idx_qa_pairs_active 
ON rag_helpdesk.qa_pairs(is_active, is_verified);

CREATE INDEX IF NOT EXISTS idx_search_history_session 
ON rag_helpdesk.search_history(session_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_logs_status 
ON rag_helpdesk.ingestion_logs(status, started_at DESC);

-- Insert default configuration
INSERT INTO rag_helpdesk.system_config (config_key, config_value, description)
VALUES 
    ('version', '"1.0"', 'Database schema version'),
    ('rrf_k', '60', 'RRF constant for hybrid ranking'),
    ('top_k', '3', 'Default number of top results'),
    ('chunk_size', '1000', 'Default chunk size in characters'),
    ('chunk_overlap', '200', 'Default chunk overlap in characters')
ON CONFLICT (config_key) DO NOTHING;