"""
Test database routing functionality
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.agents.nodes import RAGNodes
from src.state.rag_state import RAGState
from src.prompts.helpdesk_prompts import HelpDeskAgentPrompts


class TestDatabaseRouting:
    """Test database routing node functionality"""
    
    @pytest.fixture
    def nodes(self):
        """Create RAGNodes instance with mocked dependencies"""
        with patch('src.agents.nodes.get_settings') as mock_settings, \
             patch('src.agents.nodes.get_db_manager') as mock_db, \
             patch('src.agents.nodes.get_text_processor') as mock_text:
            
            # Mock settings to avoid initialization errors
            mock_settings.return_value.llm.provider = "openai"
            mock_settings.return_value.llm.api_key = "test-key"
            mock_settings.return_value.llm.chat_model = "gpt-3.5-turbo"
            mock_settings.return_value.llm.embed_model = "text-embedding-ada-002"
            mock_settings.return_value.llm.temperature = 0.3
            mock_settings.return_value.llm.max_tokens = 1000
            
            # Mock database manager
            mock_db.return_value.initialize = Mock()
            
            # Create nodes with OpenAI (which should work without actual API)
            with patch('src.agents.nodes.ChatOpenAI'), \
                 patch('src.agents.nodes.OpenAIEmbeddings'):
                nodes = RAGNodes()
                nodes.llm = Mock()
                nodes.embeddings = Mock()
                nodes.db = mock_db.return_value
                nodes.text_processor = mock_text.return_value
                
                # Add prompts for routing
                from src.prompts.helpdesk_prompts import HelpDeskAgentPrompts
                nodes.prompts = HelpDeskAgentPrompts()
                
                return nodes
    
    def test_route_database_qa_priority_patterns(self, nodes):
        """Test routing for QA priority patterns"""
        # Test patterns that should route to QA
        qa_patterns = [
            "パスワードを忘れました",
            "ログインできません",
            "エラーが発生しました",
            "システムが動かない",
            "画面が表示されない",
            "アクセスに失敗しました"
        ]
        
        for query in qa_patterns:
            state = {"query": query}
            
            # Mock LLM response
            nodes.llm.invoke = Mock(return_value=Mock(content="ROUTE: manual_only\nREASON: test\nKEYWORDS: \nCONFIDENCE: 高"))
            
            result = nodes.route_database(state)
            
            # Should be corrected to qa_first due to heuristics
            assert result["database_route"] in ["qa_first", "qa_only", "parallel"], \
                f"Query '{query}' should route to QA but got {result['database_route']}"
    
    def test_route_database_manual_priority_patterns(self, nodes):
        """Test routing for manual priority patterns"""
        # Test patterns that should route to manual
        manual_patterns = [
            "インストール手順を教えて",
            "設定方法について",
            "システムの仕様を確認したい",
            "機能一覧を見たい",
            "構成の詳細を知りたい"
        ]
        
        for query in manual_patterns:
            state = {"query": query}
            
            # Mock LLM response
            nodes.llm.invoke = Mock(return_value=Mock(content="ROUTE: qa_only\nREASON: test\nKEYWORDS: \nCONFIDENCE: 高"))
            
            result = nodes.route_database(state)
            
            # Should be corrected to manual_first due to heuristics
            assert result["database_route"] in ["manual_first", "manual_only", "parallel"], \
                f"Query '{query}' should route to manual but got {result['database_route']}"
    
    def test_parse_routing_result(self, nodes):
        """Test parsing of routing results"""
        # Test complete result
        result = """ROUTE: manual_first
REASON: Installation related query
KEYWORDS: install, setup, configuration
CONFIDENCE: 高"""
        
        parsed = nodes._parse_routing_result(result)
        
        assert parsed["route"] == "manual_first"
        assert parsed["reason"] == "Installation related query"
        assert parsed["keywords"] == ["install", "setup", "configuration"]
        assert parsed["confidence"] == "高"
        
        # Test partial result
        result = "ROUTE: qa_only"
        parsed = nodes._parse_routing_result(result)
        
        assert parsed["route"] == "qa_only"
        assert parsed["reason"] == ""
        assert parsed["keywords"] == []
        assert parsed["confidence"] == "中"  # Default
    
    def test_determine_search_strategy(self, nodes):
        """Test search strategy determination from routing"""
        test_cases = [
            ("manual_only", "fts"),
            ("qa_only", "vector"),
            ("manual_first", "hybrid_manual_priority"),
            ("qa_first", "hybrid_qa_priority"),
            ("parallel", "hybrid"),
            ("unknown", "hybrid")  # Default
        ]
        
        for route, expected_strategy in test_cases:
            route_info = {"route": route}
            strategy = nodes._determine_search_strategy(route_info)
            assert strategy == expected_strategy, \
                f"Route '{route}' should map to strategy '{expected_strategy}' but got '{strategy}'"
    
    def test_fallback_routing(self, nodes):
        """Test fallback routing when LLM is unavailable"""
        # Test error-related query
        result = nodes._fallback_routing("ログインできません。エラーが出ます。")
        assert "qa_first" in result
        
        # Test manual-related query
        result = nodes._fallback_routing("インストール手順を教えてください")
        assert "manual_first" in result
        
        # Test general query
        result = nodes._fallback_routing("システムについて教えて")
        assert "parallel" in result
    
    def test_route_database_with_error(self, nodes):
        """Test routing behavior when error occurs"""
        state = {"query": "test query"}
        
        # Mock LLM to raise exception
        nodes.llm.invoke = Mock(side_effect=Exception("LLM error"))
        
        result = nodes.route_database(state)
        
        # Should return default routing
        assert result["database_route"] == "parallel"
        assert result["route_confidence"] == "低"
        assert result["search_strategy"] == "hybrid"
        assert "Error" in result["route_reason"]


class TestWeightedRRFFusion:
    """Test weighted RRF fusion with routing priorities"""
    
    @pytest.fixture
    def nodes(self):
        """Create RAGNodes instance"""
        with patch('src.agents.nodes.get_settings') as mock_settings, \
             patch('src.agents.nodes.get_db_manager') as mock_db, \
             patch('src.agents.nodes.get_text_processor'):
            # Mock settings
            mock_settings.return_value.rag.rrf_k = 60
            mock_settings.return_value.rag.top_k = 3
            mock_settings.return_value.llm.provider = "openai"
            mock_settings.return_value.llm.api_key = "test-key"
            mock_settings.return_value.llm.chat_model = "gpt-3.5-turbo"
            mock_settings.return_value.llm.embed_model = "text-embedding-ada-002"
            mock_settings.return_value.llm.temperature = 0.3
            mock_settings.return_value.llm.max_tokens = 1000
            
            # Mock database manager
            mock_db.return_value.initialize = Mock()
            
            with patch('src.agents.nodes.ChatOpenAI'), \
                 patch('src.agents.nodes.OpenAIEmbeddings'):
                nodes = RAGNodes()
                return nodes
    
    def test_rrf_fusion_manual_priority(self, nodes):
        """Test RRF fusion with manual priority weighting"""
        from langchain_core.documents import Document
        
        # Create test documents
        fts_docs = [
            Document(page_content="Manual content 1", metadata={"doc_id": "m1", "score": 0.9}),
            Document(page_content="Manual content 2", metadata={"doc_id": "m2", "score": 0.8})
        ]
        
        vector_docs = [
            Document(page_content="QA content 1", metadata={"qa_id": "q1", "score": 0.95}),
            Document(page_content="QA content 2", metadata={"qa_id": "q2", "score": 0.85})
        ]
        
        state = {
            "fts_results": fts_docs,
            "vector_results": vector_docs,
            "database_route": "manual_first"
        }
        
        result = nodes.rrf_fusion(state)
        
        # Manual should be weighted higher (0.7 vs 0.3)
        # First result should be from manual docs
        assert len(result["rrf_results"]) <= 3
        assert result["rrf_results"][0].metadata.get("doc_id") == "m1"
    
    def test_rrf_fusion_qa_priority(self, nodes):
        """Test RRF fusion with QA priority weighting"""
        from langchain_core.documents import Document
        
        # Create test documents
        fts_docs = [
            Document(page_content="Manual content", metadata={"doc_id": "m1", "score": 0.95})
        ]
        
        vector_docs = [
            Document(page_content="QA content", metadata={"qa_id": "q1", "score": 0.9})
        ]
        
        state = {
            "fts_results": fts_docs,
            "vector_results": vector_docs,
            "database_route": "qa_first"
        }
        
        result = nodes.rrf_fusion(state)
        
        # QA should be weighted higher (0.7 vs 0.3)
        # First result should be from QA
        assert result["rrf_results"][0].metadata.get("qa_id") == "q1"
    
    def test_rrf_fusion_single_source(self, nodes):
        """Test RRF fusion when only one source is selected"""
        from langchain_core.documents import Document
        
        # Test manual_only
        fts_docs = [
            Document(page_content="Manual content", metadata={"doc_id": "m1", "score": 0.9})
        ]
        
        state = {
            "fts_results": fts_docs,
            "vector_results": [],
            "database_route": "manual_only"
        }
        
        result = nodes.rrf_fusion(state)
        assert len(result["rrf_results"]) == 1
        assert result["rrf_results"][0].metadata.get("doc_id") == "m1"
        
        # Test qa_only
        vector_docs = [
            Document(page_content="QA content", metadata={"qa_id": "q1", "score": 0.9})
        ]
        
        state = {
            "fts_results": [],
            "vector_results": vector_docs,
            "database_route": "qa_only"
        }
        
        result = nodes.rrf_fusion(state)
        assert len(result["rrf_results"]) == 1
        assert result["rrf_results"][0].metadata.get("qa_id") == "q1"


class TestSearchNodesWithRouting:
    """Test search nodes with database routing support"""
    
    @pytest.fixture
    def nodes(self):
        """Create RAGNodes instance"""
        with patch('src.agents.nodes.get_settings') as mock_settings, \
             patch('src.agents.nodes.get_db_manager') as mock_db, \
             patch('src.agents.nodes.get_text_processor') as mock_text:
            
            # Mock settings
            mock_settings.return_value.llm.provider = "openai"
            mock_settings.return_value.llm.api_key = "test-key"
            mock_settings.return_value.llm.chat_model = "gpt-3.5-turbo"
            mock_settings.return_value.llm.embed_model = "text-embedding-ada-002"
            mock_settings.return_value.llm.temperature = 0.3
            mock_settings.return_value.llm.max_tokens = 1000
            
            # Mock database methods
            mock_db.return_value.initialize = Mock()
            mock_db.return_value.search_manual_fts = Mock(return_value=[])
            mock_db.return_value.search_qa_vector = Mock(return_value=[])
            
            # Mock text processor
            mock_text.return_value.generate_search_tokens = Mock(return_value="test tokens")
            
            with patch('src.agents.nodes.ChatOpenAI'), \
                 patch('src.agents.nodes.OpenAIEmbeddings'):
                nodes = RAGNodes()
                nodes.embeddings = Mock()
                nodes.embeddings.embed_query = Mock(return_value=[0.1] * 1536)
                nodes.db = mock_db.return_value
                nodes.text_processor = mock_text.return_value
                
                return nodes
    
    def test_search_fts_skip_qa_only(self, nodes):
        """Test FTS search skips when route is qa_only"""
        state = {
            "query": "test query",
            "database_route": "qa_only",
            "search_keywords": []
        }
        
        result = nodes.search_fts(state)
        
        # Should skip FTS search
        assert result["fts_results"] == []
        nodes.db.search_manual_fts.assert_not_called()
    
    def test_search_vector_skip_manual_only(self, nodes):
        """Test vector search skips when route is manual_only"""
        state = {
            "query": "test query",
            "database_route": "manual_only"
        }
        
        result = nodes.search_vector(state)
        
        # Should skip vector search
        assert result["vector_results"] == []
        nodes.db.search_qa_vector.assert_not_called()
    
    def test_search_with_routing_keywords(self, nodes):
        """Test search includes routing keywords"""
        state = {
            "query": "test query",
            "database_route": "manual_first",
            "search_keywords": ["keyword1", "keyword2"]
        }
        
        # Mock database response
        nodes.db.search_manual_fts.return_value = [
            {"doc_id": "1", "title": "Test", "content": "Test content", "score": 0.9}
        ]
        
        result = nodes.search_fts(state)
        
        # Should include keywords in search
        nodes.text_processor.generate_search_tokens.assert_called_with("test query")
        nodes.db.search_manual_fts.assert_called()
        call_args = nodes.db.search_manual_fts.call_args[0][0]
        assert "keyword1" in call_args
        assert "keyword2" in call_args


class TestPromptManagement:
    """Test prompt management for database routing"""
    
    def test_database_router_prompts(self):
        """Test database router prompt generation"""
        prompts = HelpDeskAgentPrompts()
        
        messages = prompts.get_database_router_messages("パスワードを忘れました")
        
        assert len(messages) == 2
        assert messages[0][0] == "system"
        assert "データベースルーティング専門家" in messages[0][1]
        assert messages[1][0] == "user"
        assert "パスワードを忘れました" in messages[1][1]
        assert "ROUTE:" in messages[1][1]
        assert "manual_only/qa_only" in messages[1][1]
    
    def test_search_strategy_prompts(self):
        """Test search strategy prompt generation"""
        prompts = HelpDeskAgentPrompts()
        
        messages = prompts.get_search_strategy_messages(
            database_route="manual_first",
            question_type="procedure"
        )
        
        assert len(messages) == 1
        assert "manual_first" in messages[0][1]
        assert "procedure" in messages[0][1]
        assert "keyword_based" in messages[0][1]
        assert "semantic" in messages[0][1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])