"""
LangChain retriever implementation with PostgreSQL + pgvector
"""
import logging
from typing import List, Dict, Any, Optional
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_postgres import PGVector
from langchain_core.embeddings import Embeddings
from langsmith import traceable

from src.core.config import get_settings
from src.core.database import get_db_manager
from src.utils.text_processor import get_text_processor

logger = logging.getLogger(__name__)

class HybridRetriever(BaseRetriever):
    """Custom hybrid retriever combining FTS and vector search"""
    
    db_manager: Any
    embeddings: Embeddings
    text_processor: Any
    top_k: int = 3
    search_type: str = "hybrid"  # 'hybrid', 'fts', 'vector'
    rrf_k: int = 60
    
    class Config:
        arbitrary_types_allowed = True
    
    @traceable(name="hybrid_retriever.get_relevant_documents")
    def _get_relevant_documents(
        self, 
        query: str, 
        *, 
        run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        """
        Get relevant documents using hybrid search
        
        Args:
            query: Search query
            run_manager: Callback manager
        
        Returns:
            List of relevant documents
        """
        documents = []
        
        # FTS Search
        if self.search_type in ["hybrid", "fts"]:
            fts_docs = self._search_fts(query)
            documents.extend(fts_docs)
        
        # Vector Search
        if self.search_type in ["hybrid", "vector"]:
            vector_docs = self._search_vector(query)
            documents.extend(vector_docs)
        
        # Apply RRF if hybrid
        if self.search_type == "hybrid" and documents:
            documents = self._apply_rrf(fts_docs, vector_docs)
        
        # Limit to top_k
        return documents[:self.top_k]
    
    def _search_fts(self, query: str) -> List[Document]:
        """Perform full-text search"""
        tokens = self.text_processor.generate_search_tokens(query)
        results = self.db_manager.search_manual_fts(tokens, limit=10)
        
        documents = []
        for r in results:
            doc = Document(
                page_content=r.get("content", ""),
                metadata={
                    "doc_id": r.get("doc_id"),
                    "title": r.get("title"),
                    "source_type": "manual",
                    "search_type": "fts",
                    "score": r.get("score", 0.0)
                }
            )
            documents.append(doc)
        
        return documents
    
    def _search_vector(self, query: str) -> List[Document]:
        """Perform vector search"""
        embedding = self.embeddings.embed_query(query)
        results = self.db_manager.search_qa_vector(embedding, limit=10)
        
        documents = []
        for r in results:
            doc = Document(
                page_content=f"Q: {r.get('question', '')}\nA: {r.get('answer', '')}",
                metadata={
                    "qa_id": r.get("qa_id"),
                    "category": r.get("category"),
                    "source_type": "qa",
                    "search_type": "vector",
                    "score": r.get("score", 0.0)
                }
            )
            documents.append(doc)
        
        return documents
    
    def _apply_rrf(self, fts_docs: List[Document], vector_docs: List[Document]) -> List[Document]:
        """Apply Reciprocal Rank Fusion"""
        doc_scores = {}
        
        # Score FTS results
        for rank, doc in enumerate(fts_docs):
            doc_id = doc.metadata.get("doc_id") or doc.metadata.get("qa_id")
            if doc_id:
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {"doc": doc, "score": 0.0}
                doc_scores[doc_id]["score"] += 1.0 / (self.rrf_k + rank + 1)
        
        # Score vector results
        for rank, doc in enumerate(vector_docs):
            doc_id = doc.metadata.get("doc_id") or doc.metadata.get("qa_id")
            if doc_id:
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {"doc": doc, "score": 0.0}
                doc_scores[doc_id]["score"] += 1.0 / (self.rrf_k + rank + 1)
        
        # Sort by RRF score
        sorted_items = sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in sorted_items]

class PGVectorRetriever:
    """PostgreSQL pgvector retriever using LangChain"""
    
    def __init__(self, embeddings: Embeddings):
        """
        Initialize PGVector retriever
        
        Args:
            embeddings: Embeddings model
        """
        self.settings = get_settings()
        self.embeddings = embeddings
        self.connection_string = self._build_connection_string()
        self.collection_name = "documents"
    
    def _build_connection_string(self) -> str:
        """Build PostgreSQL connection string"""
        # Parse the PG_URL from settings
        db_url = self.settings.database.url
        # Format: postgresql://username:password@host:port/database
        return PGVector.connection_string_from_db_params(
            driver="psycopg2",
            database=db_url.split("/")[-1],
            user=db_url.split("//")[1].split(":")[0],
            password=db_url.split("//")[1].split(":")[1].split("@")[0],
            host=db_url.split("@")[1].split(":")[0],
            port=db_url.split(":")[-1].split("/")[0]
        )
    
    @traceable(name="pgvector_retriever.create_retriever")
    def create_retriever(self, search_type: str = "similarity", k: int = 3) -> BaseRetriever:
        """
        Create PGVector retriever
        
        Args:
            search_type: Type of search ('similarity', 'mmr')
            k: Number of documents to retrieve
        
        Returns:
            Configured retriever
        """
        vector_store = PGVector(
            collection_name=self.collection_name,
            connection_string=self.connection_string,
            embedding_function=self.embeddings,
        )
        
        if search_type == "mmr":
            return vector_store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": k,
                    "fetch_k": k * 3,
                    "lambda_mult": 0.5
                }
            )
        else:
            return vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
    
    @traceable(name="pgvector_retriever.add_documents")
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to vector store
        
        Args:
            documents: List of documents to add
        
        Returns:
            List of document IDs
        """
        vector_store = PGVector(
            collection_name=self.collection_name,
            connection_string=self.connection_string,
            embedding_function=self.embeddings,
        )
        
        return vector_store.add_documents(documents)