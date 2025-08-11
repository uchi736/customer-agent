"""
Constants for XYZ System Helpdesk Agent
"""

# RAG Configuration
DEFAULT_TOP_K = 3
DEFAULT_RRF_K = 60
MAX_REFLECTION_RETRIES = 3

# Text Processing
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
MAX_TOKENS_PER_CHUNK = 8191

# Model Configuration
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TIMEOUT = 120

# Embedding Dimensions
OPENAI_EMBEDDING_DIM = 1536
VERTEX_EMBEDDING_DIM = 768

# Database
DEFAULT_POOL_SIZE = 10
DEFAULT_STATEMENT_TIMEOUT = 30000

# Confidence Thresholds
MIN_CONFIDENCE_FOR_ANSWER = 0.5
REFLECTION_CONFIDENCE_THRESHOLD = 0.8

# Search Types
SEARCH_TYPE_HYBRID = "hybrid"
SEARCH_TYPE_FTS = "fts"
SEARCH_TYPE_VECTOR = "vector"

# Document Types
DOC_TYPE_MANUAL = "manual"
DOC_TYPE_QA = "qa"

# File Types
SUPPORTED_MANUAL_FORMATS = ['.pdf', '.html', '.htm', '.txt']
SUPPORTED_QA_FORMATS = ['.csv', '.json']

# Task Types for Vertex AI Embeddings
TASK_TYPE_RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_TYPE_RETRIEVAL_QUERY = "RETRIEVAL_QUERY"

# Batch Processing
DEFAULT_BATCH_SIZE = 20
DEFAULT_INGESTION_BATCH_SIZE = 100

# Japanese Stopwords
JAPANESE_STOPWORDS = {
    'これ', 'それ', 'あれ', 'この', 'その', 'あの', 'ここ', 'そこ', 'あそこ',
    'こちら', 'そちら', 'あちら', 'どこ', 'だれ', 'なに', 'なん', 'いつ',
    'どう', 'どんな', 'どの', 'です', 'ます', 'ました', 'でした', 'だ', 'である',
    'する', 'した', 'している', 'される', 'された', 'させる', 'させた',
    'ある', 'あった', 'ない', 'なかった', 'いる', 'いた', 'いない', 'いなかった'
}