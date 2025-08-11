"""
RAG State definition for LangGraph
"""
from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict
from langchain_core.documents import Document
from dataclasses import dataclass

@dataclass
class Citation:
    """Citation information"""
    source_id: str
    source_type: str  # 'manual' or 'qa'
    title: str
    content_snippet: str
    relevance_score: float

@dataclass 
class GeneratedAnswer:
    """Generated answer with metadata"""
    answer_text: str
    citations: List[Citation]
    confidence_score: float
    reflection_notes: Optional[str] = None
    reflection_count: int = 0

class RAGState(TypedDict):
    """State for RAG graph execution"""
    # Input
    query: str
    session_id: str
    
    # Database routing
    database_route: Optional[str]  # 'manual_only', 'qa_only', 'manual_first', 'qa_first', 'parallel'
    route_reason: Optional[str]
    search_keywords: Optional[List[str]]
    route_confidence: Optional[str]  # '高', '中', '低'
    
    # Search planning
    search_plan: List[str]
    search_strategy: str  # 'hybrid', 'fts', 'vector', 'manual_only', 'qa_only', etc.
    
    # Search results
    fts_results: List[Document]
    vector_results: List[Document]
    rrf_results: List[Document]
    
    # Answer generation
    generated_answer: Optional[GeneratedAnswer]
    
    # Reflection
    reflection_count: int
    should_reflect: bool
    reflection_notes: List[str]
    
    # Metadata
    processing_time_ms: int
    error: Optional[str]