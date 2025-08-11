"""
Tests for RAG search engine
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.rag.search_engine import RAGSearchEngine, SearchResult, SearchOptimizer

class TestSearchResult:
    """Test SearchResult dataclass"""
    
    def test_search_result_creation(self):
        """Test creating a SearchResult"""
        result = SearchResult(
            doc_id="test_id",
            source_type="manual",
            title="Test Title",
            content="Test content",
            score=0.95,
            rank=1,
            metadata={"key": "value"}
        )
        
        assert result.doc_id == "test_id"
        assert result.source_type == "manual"
        assert result.title == "Test Title"
        assert result.score == 0.95
        assert result.rank == 1
    
    def test_search_result_to_dict(self):
        """Test converting SearchResult to dictionary"""
        result = SearchResult(
            doc_id="test_id",
            source_type="qa",
            title="Test QA",
            content="Answer content",
            score=0.85,
            rank=2,
            metadata={"category": "general"}
        )
        
        result_dict = result.to_dict()
        assert isinstance(result_dict, dict)
        assert result_dict['doc_id'] == "test_id"
        assert result_dict['source_type'] == "qa"
        assert result_dict['score'] == 0.85

class TestRAGSearchEngine:
    """Test RAG search engine functionality"""
    
    @pytest.fixture
    def search_engine(self):
        """Create search engine instance"""
        with patch('src.rag.search_engine.get_settings') as mock_settings:
            mock_settings.return_value.rag.top_k = 3
            mock_settings.return_value.rag.rrf_k = 60
            mock_settings.return_value.rag.enable_reranking = True
            
            with patch('src.rag.search_engine.get_db_manager'):
                with patch('src.rag.search_engine.get_text_processor'):
                    with patch('src.rag.search_engine.get_embedding_generator'):
                        engine = RAGSearchEngine()
                        return engine
    
    def test_search_hybrid(self, search_engine):
        """Test hybrid search"""
        with patch.object(search_engine, '_search_hybrid') as mock_hybrid:
            mock_hybrid.return_value = [
                SearchResult(
                    doc_id="1",
                    source_type="manual",
                    title="Test",
                    content="Content",
                    score=0.9,
                    rank=1,
                    metadata={}
                )
            ]
            
            results = search_engine.search("test query", top_k=3, search_type="hybrid")
            assert len(results) == 1
            assert results[0].doc_id == "1"
    
    def test_apply_rrf(self, search_engine):
        """Test RRF ranking fusion"""
        fts_results = [
            {'doc_id': '1', 'title': 'Doc 1', 'content': 'Content 1', 'rank': 0.8},
            {'doc_id': '2', 'title': 'Doc 2', 'content': 'Content 2', 'rank': 0.7}
        ]
        
        vector_results = [
            {'qa_id': '3', 'question': 'Q1', 'answer': 'A1', 'similarity': 0.9},
            {'qa_id': '1', 'question': 'Q2', 'answer': 'A2', 'similarity': 0.85}
        ]
        
        results = search_engine._apply_rrf(fts_results, vector_results, top_k=3)
        
        assert len(results) <= 3
        assert all(isinstance(r, SearchResult) for r in results)
        assert all(hasattr(r, 'score') for r in results)
    
    def test_rerank_results(self, search_engine):
        """Test result reranking"""
        results = [
            SearchResult(
                doc_id="1",
                source_type="manual",
                title="Password Reset",
                content="How to reset password",
                score=0.8,
                rank=1,
                metadata={}
            ),
            SearchResult(
                doc_id="2",
                source_type="qa",
                title="Login Issues",
                content="Cannot login",
                score=0.75,
                rank=2,
                metadata={}
            )
        ]
        
        # Mock text processor
        with patch.object(search_engine.text_processor, 'tokenize') as mock_tokenize:
            mock_tokenize.return_value = ["password", "reset"]
            
            reranked = search_engine.rerank_results(results, "password reset")
            
            # QA results should get a slight boost
            assert reranked[0].score >= results[0].score

class TestSearchOptimizer:
    """Test search query optimization"""
    
    def test_optimize_query(self):
        """Test query optimization"""
        mock_processor = Mock()
        mock_processor.tokenize.return_value = ["test", "query", "optimization"]
        mock_processor.extract_keywords.return_value = [
            ("test", 0.5),
            ("query", 0.4),
            ("optimization", 0.3)
        ]
        
        optimized = SearchOptimizer.optimize_query("test query optimization", mock_processor)
        assert "test" in optimized
        assert "query" in optimized
    
    def test_deduplicate_results(self):
        """Test result deduplication"""
        results = [
            SearchResult(
                doc_id="1",
                source_type="manual",
                title="Test",
                content="Duplicate content",
                score=0.9,
                rank=1,
                metadata={}
            ),
            SearchResult(
                doc_id="2",
                source_type="manual",
                title="Test",
                content="Duplicate content",
                score=0.85,
                rank=2,
                metadata={}
            ),
            SearchResult(
                doc_id="3",
                source_type="qa",
                title="Different",
                content="Different content",
                score=0.8,
                rank=3,
                metadata={}
            )
        ]
        
        deduplicated = SearchOptimizer.deduplicate_results(results)
        assert len(deduplicated) == 2  # One duplicate removed