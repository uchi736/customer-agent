"""
Custom exceptions for XYZ System Helpdesk Agent
"""

class RAGException(Exception):
    """Base exception for RAG system"""
    pass

class ConfigurationError(RAGException):
    """Configuration-related errors"""
    pass

class DatabaseError(RAGException):
    """Database operation errors"""
    pass

class EmbeddingError(RAGException):
    """Embedding generation errors"""
    pass

class SearchError(RAGException):
    """Search operation errors"""
    pass

class IngestionError(RAGException):
    """Document ingestion errors"""
    pass

class LLMError(RAGException):
    """LLM-related errors"""
    pass

class ValidationError(RAGException):
    """Data validation errors"""
    pass