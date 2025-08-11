"""
RAG search engine with hybrid FTS + Vector search and RRF ranking
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import uuid

from src.core.config import get_settings
from src.core.database import get_db_manager
from src.utils.text_processor import get_text_processor
from src.llm.embeddings import get_embedding_generator

logger = logging.getLogger(__name__)

@dataclass
class SearchResult:
    """Search result container"""
    doc_id: str
    source_type: str  # 'manual' or 'qa'
    title: Optional[str]
    content: str
    score: float
    rank: int
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'doc_id': self.doc_id,
            'source_type': self.source_type,
            'title': self.title,
            'content': self.content,
            'score': self.score,
            'rank': self.rank,
            'metadata': self.metadata
        }

class RAGSearchEngine:
    """Hybrid search engine with FTS and vector search"""
    
    def __init__(self):
        self.settings = get_settings()
        self.db = get_db_manager()
        self.text_processor = get_text_processor()
        self.embedding_generator = get_embedding_generator()
        
        # Initialize database
        self.db.initialize()
    
    def search(self, 
              query: str, 
              top_k: Optional[int] = None,
              search_type: str = 'hybrid') -> List[SearchResult]:
        """
        Main search interface
        
        Args:
            query: Search query text
            top_k: Number of results to return
            search_type: 'fts', 'vector', or 'hybrid'
        """
        top_k = top_k or self.settings.rag.top_k
        
        if search_type == 'fts':
            return self._search_fts_only(query, top_k)
        elif search_type == 'vector':
            return self._search_vector_only(query, top_k)
        else:  # hybrid
            return self._search_hybrid(query, top_k)
    
    def _search_fts_only(self, query: str, top_k: int) -> List[SearchResult]:
        """Full-text search only"""
        # Generate search tokens
        query_tokens = self.text_processor.generate_search_tokens(query)
        
        if not query_tokens:
            logger.warning("No valid tokens generated from query")
            return []
        
        # Search manual documents
        fts_results = self.db.search_manual_fts(query_tokens, limit=top_k * 2)
        
        # Convert to SearchResult objects
        results = []
        for idx, result in enumerate(fts_results[:top_k]):
            search_result = SearchResult(
                doc_id=str(result['doc_id']),
                source_type='manual',
                title=result.get('title'),
                content=result['content'],
                score=float(result.get('rank', 0)),
                rank=idx + 1,
                metadata={
                    'section': result.get('section'),
                    'page': result.get('page'),
                    'version': result.get('version'),
                    'source_path': result.get('source_path'),
                    'updated_at': str(result.get('updated_at'))
                }
            )
            results.append(search_result)
        
        return results
    
    def _search_vector_only(self, query: str, top_k: int) -> List[SearchResult]:
        """Vector search only"""
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        if not query_embedding:
            logger.warning("Failed to generate query embedding")
            return []
        
        # Search QA pairs
        vector_results = self.db.search_qa_vector(query_embedding, limit=top_k * 2)
        
        # Convert to SearchResult objects
        results = []
        for idx, result in enumerate(vector_results[:top_k]):
            search_result = SearchResult(
                doc_id=str(result['qa_id']),
                source_type='qa',
                title=result.get('question'),
                content=result['answer'],
                score=float(result.get('similarity', 0)),
                rank=idx + 1,
                metadata={
                    'question': result.get('question'),
                    'category': result.get('category'),
                    'tags': result.get('tags', []),
                    'source_system': result.get('source_system'),
                    'updated_at': str(result.get('updated_at'))
                }
            )
            results.append(search_result)
        
        return results
    
    def _search_hybrid(self, query: str, top_k: int) -> List[SearchResult]:
        """Hybrid search with RRF ranking"""
        # Expand query for better coverage
        expanded_queries = self.text_processor.expand_query(query)
        
        # FTS search
        query_tokens = self.text_processor.generate_search_tokens(query)
        fts_results = []
        if query_tokens:
            fts_results = self.db.search_manual_fts(query_tokens, limit=top_k * 3)
        
        # Vector search (skip if not available)
        vector_results = []
        try:
            query_embedding = self.embedding_generator.generate_embedding(query)
            if query_embedding:
                vector_results = self.db.search_qa_vector(query_embedding, limit=top_k * 3)
        except Exception as e:
            logger.warning(f"Vector search skipped: {e}")
            vector_results = []
        
        # Apply RRF (Reciprocal Rank Fusion)
        rrf_results = self._apply_rrf(fts_results, vector_results, top_k)
        
        return rrf_results
    
    def _apply_rrf(self, 
                   fts_results: List[Dict], 
                   vector_results: List[Dict],
                   top_k: int) -> List[SearchResult]:
        """Apply Reciprocal Rank Fusion to combine results"""
        k = self.settings.rag.rrf_k
        rrf_scores = {}
        result_data = {}
        
        # Process FTS results
        for rank, result in enumerate(fts_results, 1):
            doc_id = f"manual_{result['doc_id']}"
            rrf_score = 1.0 / (k + rank)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + rrf_score
            
            if doc_id not in result_data:
                result_data[doc_id] = {
                    'doc_id': str(result['doc_id']),
                    'source_type': 'manual',
                    'title': result.get('title'),
                    'content': result['content'],
                    'fts_rank': rank,
                    'fts_score': float(result.get('rank', 0)),
                    'metadata': {
                        'section': result.get('section'),
                        'page': result.get('page'),
                        'version': result.get('version'),
                        'source_path': result.get('source_path'),
                        'updated_at': str(result.get('updated_at'))
                    }
                }
        
        # Process vector results
        for rank, result in enumerate(vector_results, 1):
            doc_id = f"qa_{result['qa_id']}"
            rrf_score = 1.0 / (k + rank)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + rrf_score
            
            if doc_id not in result_data:
                result_data[doc_id] = {
                    'doc_id': str(result['qa_id']),
                    'source_type': 'qa',
                    'title': result.get('question'),
                    'content': result['answer'],
                    'vector_rank': rank,
                    'vector_score': float(result.get('similarity', 0)),
                    'metadata': {
                        'question': result.get('question'),
                        'category': result.get('category'),
                        'tags': result.get('tags', []),
                        'source_system': result.get('source_system'),
                        'updated_at': str(result.get('updated_at'))
                    }
                }
        
        # Sort by RRF score
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Create SearchResult objects
        final_results = []
        for rank, (doc_id, rrf_score) in enumerate(sorted_results[:top_k], 1):
            data = result_data[doc_id]
            search_result = SearchResult(
                doc_id=data['doc_id'],
                source_type=data['source_type'],
                title=data['title'],
                content=data['content'],
                score=rrf_score,
                rank=rank,
                metadata=data['metadata']
            )
            
            # Add search method metadata
            search_result.metadata['search_method'] = 'hybrid_rrf'
            search_result.metadata['fts_rank'] = data.get('fts_rank')
            search_result.metadata['vector_rank'] = data.get('vector_rank')
            search_result.metadata['rrf_score'] = rrf_score
            
            final_results.append(search_result)
        
        return final_results
    
    def rerank_results(self, 
                      results: List[SearchResult], 
                      query: str) -> List[SearchResult]:
        """Rerank results based on additional criteria"""
        if not self.settings.rag.enable_reranking:
            return results
        
        # Simple reranking based on:
        # 1. Recency (prefer newer documents)
        # 2. Source type preference
        # 3. Content relevance
        
        for result in results:
            rerank_score = result.score
            
            # Boost QA pairs slightly (they're more targeted)
            if result.source_type == 'qa':
                rerank_score *= 1.1
            
            # Boost if title matches query terms
            if result.title:
                query_terms = set(self.text_processor.tokenize(query))
                title_terms = set(self.text_processor.tokenize(result.title))
                overlap = len(query_terms & title_terms)
                if overlap > 0:
                    rerank_score *= (1 + 0.1 * overlap)
            
            result.score = rerank_score
        
        # Re-sort by new scores
        results.sort(key=lambda x: x.score, reverse=True)
        
        # Update ranks
        for idx, result in enumerate(results, 1):
            result.rank = idx
        
        return results
    
    def format_search_results(self, results: List[SearchResult]) -> str:
        """Format search results for LLM context"""
        if not results:
            return "検索結果が見つかりませんでした。"
        
        formatted_parts = []
        for result in results:
            if result.source_type == 'manual':
                source_info = f"マニュアル: {result.title or 'No title'}"
                if result.metadata.get('section'):
                    source_info += f" - {result.metadata['section']}"
                if result.metadata.get('page'):
                    source_info += f" (Page {result.metadata['page']})"
            else:  # qa
                source_info = f"QA: {result.metadata.get('category', 'General')}"
            
            formatted_parts.append(f"""
【検索結果 {result.rank}】
出典: {source_info}
内容:
{result.content[:500]}{'...' if len(result.content) > 500 else ''}
---""")
        
        return "\n".join(formatted_parts)
    
    def log_search(self, 
                  query: str, 
                  results: List[SearchResult],
                  session_id: Optional[str] = None) -> str:
        """Log search query and results"""
        if not session_id:
            session_id = str(uuid.uuid4())
        
        # Prepare search data for logging
        search_data = {
            'session_id': session_id,
            'query_text': query,
            'search_type': 'hybrid',
            'rrf_results': [r.to_dict() for r in results],
            'selected_docs': [r.doc_id for r in results[:self.settings.rag.top_k]]
        }
        
        # Log to database (implement if needed)
        logger.info(f"Search logged - Session: {session_id}, Query: {query[:50]}...")
        
        return session_id

class SearchOptimizer:
    """Optimize search queries and results"""
    
    @staticmethod
    def optimize_query(query: str, text_processor) -> str:
        """Optimize query for better search results"""
        # Remove noise words
        tokens = text_processor.tokenize(query)
        
        # Keep important keywords
        keywords = text_processor.extract_keywords(query, max_keywords=5)
        keyword_terms = [kw[0] for kw in keywords]
        
        # Reconstruct optimized query
        optimized = ' '.join(keyword_terms)
        
        return optimized if optimized else query
    
    @staticmethod
    def deduplicate_results(results: List[SearchResult], 
                          threshold: float = 0.9) -> List[SearchResult]:
        """Remove duplicate or very similar results"""
        if len(results) <= 1:
            return results
        
        unique_results = [results[0]]
        
        for result in results[1:]:
            is_duplicate = False
            
            for unique in unique_results:
                # Simple content similarity check
                if result.source_type == unique.source_type:
                    # Check if content is very similar
                    content1 = result.content[:200]
                    content2 = unique.content[:200]
                    
                    if content1 == content2:
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                unique_results.append(result)
        
        return unique_results

# Global search engine instance
_search_engine = None

def get_search_engine() -> RAGSearchEngine:
    """Get search engine instance"""
    global _search_engine
    if _search_engine is None:
        _search_engine = RAGSearchEngine()
    return _search_engine