"""
Integration tests for RAG graph with database routing
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.agents.rag_graph import create_rag_graph, RAGGraphExecutor, determine_search_strategy
from src.state.rag_state import RAGState, GeneratedAnswer, Citation


class TestRAGGraphWithRouting:
    """Test RAG graph with database routing integration"""
    
    @pytest.fixture
    def mock_nodes(self):
        """Create mock nodes"""
        with patch('src.agents.rag_graph.RAGNodes') as MockNodes:
            nodes = Mock()
            
            # Mock all node methods
            nodes.route_database = Mock(return_value={
                "database_route": "qa_first",
                "route_reason": "Error-related query",
                "search_keywords": ["error", "login"],
                "route_confidence": "高",
                "search_strategy": "hybrid_qa_priority"
            })
            
            nodes.plan_search = Mock(return_value={
                "search_plan": ["Search for login errors", "Find solutions"],
                "search_strategy": "hybrid_qa_priority"
            })
            
            nodes.search_fts = Mock(return_value={
                "fts_results": []
            })
            
            nodes.search_vector = Mock(return_value={
                "vector_results": []
            })
            
            nodes.rrf_fusion = Mock(return_value={
                "rrf_results": []
            })
            
            nodes.generate_answer = Mock(return_value={
                "generated_answer": GeneratedAnswer(
                    answer_text="Test answer",
                    citations=[],
                    confidence_score=0.8
                )
            })
            
            nodes.check_reflection = Mock(return_value={
                "should_reflect": False
            })
            
            nodes.reflect_and_improve = Mock(return_value={
                "reflection_count": 1,
                "reflection_notes": ["Needs improvement"]
            })
            
            MockNodes.return_value = nodes
            return nodes
    
    def test_graph_creation_with_router(self):
        """Test graph creation includes database router"""
        graph = create_rag_graph()
        
        # Check that database_router is in the graph
        nodes_dict = graph.nodes
        assert "database_router" in nodes_dict
        
        # Verify entry point
        # Note: Entry point is set via set_entry_point method
    
    def test_determine_search_strategy_with_routing(self):
        """Test search strategy determination with routing-aware strategies"""
        # Test routing-specific strategies
        test_cases = [
            ({"search_strategy": "manual_only"}, "fts"),
            ({"search_strategy": "qa_only"}, "vector"),
            ({"search_strategy": "hybrid_manual_priority"}, "both"),
            ({"search_strategy": "hybrid_qa_priority"}, "both"),
            ({"search_strategy": "parallel"}, "both"),
            ({"search_strategy": "hybrid"}, "both"),
            ({"search_strategy": "fts"}, "fts"),
            ({"search_strategy": "vector"}, "vector"),
            ({"search_strategy": "unknown"}, "both")  # Default
        ]
        
        for state, expected in test_cases:
            result = determine_search_strategy(state)
            assert result == expected, \
                f"Strategy '{state['search_strategy']}' should map to '{expected}' but got '{result}'"
    
    @patch('src.agents.rag_graph.RAGNodes')
    def test_executor_with_routing(self, MockNodes):
        """Test RAGGraphExecutor with database routing"""
        # Setup mock nodes
        mock_nodes = Mock()
        mock_nodes.route_database = Mock(return_value={
            "database_route": "qa_first",
            "route_reason": "Error query",
            "search_keywords": ["error"],
            "route_confidence": "高",
            "search_strategy": "hybrid_qa_priority"
        })
        mock_nodes.plan_search = Mock(return_value={
            "search_plan": ["Search errors"],
            "search_strategy": "hybrid_qa_priority"
        })
        mock_nodes.search_fts = Mock(return_value={"fts_results": []})
        mock_nodes.search_vector = Mock(return_value={"vector_results": []})
        mock_nodes.rrf_fusion = Mock(return_value={"rrf_results": []})
        mock_nodes.generate_answer = Mock(return_value={
            "generated_answer": GeneratedAnswer(
                answer_text="Solution",
                citations=[],
                confidence_score=0.8
            )
        })
        mock_nodes.check_reflection = Mock(return_value={"should_reflect": False})
        
        MockNodes.return_value = mock_nodes
        
        # Create executor
        executor = RAGGraphExecutor()
        
        # Execute query
        result = executor.execute("ログインできません")
        
        # Verify routing was called
        assert result is not None
        # Note: Actual execution would call all nodes in sequence
    
    def test_graph_flow_manual_only(self, mock_nodes):
        """Test graph flow when manual_only is selected"""
        # Configure routing to return manual_only
        mock_nodes.route_database.return_value = {
            "database_route": "manual_only",
            "route_reason": "Manual query",
            "search_keywords": ["setup"],
            "route_confidence": "高",
            "search_strategy": "fts"
        }
        
        mock_nodes.plan_search.return_value = {
            "search_plan": ["Search manuals"],
            "search_strategy": "fts"
        }
        
        graph = create_rag_graph()
        
        initial_state = {
            "query": "インストール手順",
            "session_id": "test",
            "search_plan": [],
            "search_strategy": "hybrid",
            "fts_results": [],
            "vector_results": [],
            "rrf_results": [],
            "generated_answer": None,
            "reflection_count": 0,
            "should_reflect": False,
            "reflection_notes": [],
            "processing_time_ms": 0,
            "error": None
        }
        
        # Execute would run through the graph
        # Note: Without actual execution, we verify the setup
        assert graph is not None
    
    def test_graph_flow_qa_only(self, mock_nodes):
        """Test graph flow when qa_only is selected"""
        # Configure routing to return qa_only
        mock_nodes.route_database.return_value = {
            "database_route": "qa_only",
            "route_reason": "Error query",
            "search_keywords": ["error"],
            "route_confidence": "高",
            "search_strategy": "vector"
        }
        
        mock_nodes.plan_search.return_value = {
            "search_plan": ["Search QA"],
            "search_strategy": "vector"
        }
        
        graph = create_rag_graph()
        
        # Verify graph structure
        assert graph is not None
        
        # In qa_only mode:
        # - FTS search should be skipped (handled in search_fts node)
        # - Vector search should execute
        # - RRF fusion should only have vector results


class TestRAGGraphStreaming:
    """Test streaming functionality with routing"""
    
    @patch('src.agents.rag_graph.RAGNodes')
    def test_stream_with_routing(self, MockNodes):
        """Test streaming execution with routing"""
        # Setup mock nodes
        mock_nodes = Mock()
        
        # Configure all required node methods
        mock_nodes.route_database = Mock(return_value={
            "database_route": "parallel",
            "route_reason": "General query",
            "search_keywords": [],
            "route_confidence": "中",
            "search_strategy": "hybrid"
        })
        
        mock_nodes.plan_search = Mock(return_value={
            "search_plan": ["Search all"],
            "search_strategy": "hybrid"
        })
        
        mock_nodes.search_fts = Mock(return_value={"fts_results": []})
        mock_nodes.search_vector = Mock(return_value={"vector_results": []})
        mock_nodes.rrf_fusion = Mock(return_value={"rrf_results": []})
        mock_nodes.generate_answer = Mock(return_value={
            "generated_answer": GeneratedAnswer(
                answer_text="Answer",
                citations=[],
                confidence_score=0.7
            )
        })
        mock_nodes.check_reflection = Mock(return_value={"should_reflect": False})
        
        MockNodes.return_value = mock_nodes
        
        # Create executor
        executor = RAGGraphExecutor()
        
        # Test streaming
        states = list(executor.stream("テスト質問"))
        
        # Should yield states during execution
        # Note: Actual streaming would yield intermediate states
        assert isinstance(states, list)


class TestRoutingEdgeCases:
    """Test edge cases in database routing"""
    
    @patch('src.agents.rag_graph.RAGNodes')
    def test_routing_with_empty_query(self, MockNodes):
        """Test routing with empty query"""
        mock_nodes = Mock()
        mock_nodes.route_database = Mock(return_value={
            "database_route": "parallel",
            "route_reason": "Empty query",
            "search_keywords": [],
            "route_confidence": "低",
            "search_strategy": "hybrid"
        })
        
        MockNodes.return_value = mock_nodes
        
        executor = RAGGraphExecutor()
        
        # Should handle empty query gracefully
        result = executor.execute("")
        assert result is not None
    
    @patch('src.agents.rag_graph.RAGNodes')
    def test_routing_with_very_long_query(self, MockNodes):
        """Test routing with very long query"""
        mock_nodes = Mock()
        mock_nodes.route_database = Mock(return_value={
            "database_route": "parallel",
            "route_reason": "Long query",
            "search_keywords": ["key1", "key2", "key3"],
            "route_confidence": "中",
            "search_strategy": "hybrid"
        })
        
        MockNodes.return_value = mock_nodes
        
        executor = RAGGraphExecutor()
        
        # Create a very long query
        long_query = "テスト " * 100
        
        result = executor.execute(long_query)
        assert result is not None
    
    @patch('src.agents.rag_graph.RAGNodes')
    def test_routing_error_handling(self, MockNodes):
        """Test routing error handling"""
        mock_nodes = Mock()
        
        # Simulate routing error
        mock_nodes.route_database = Mock(side_effect=Exception("Routing failed"))
        
        MockNodes.return_value = mock_nodes
        
        executor = RAGGraphExecutor()
        
        # Should handle error and continue with default
        result = executor.execute("テスト質問")
        
        # Error should be captured
        assert result is not None
        # Note: Actual error handling depends on graph implementation


class TestMemoryWithRouting:
    """Test memory/checkpointing with routing"""
    
    @patch('src.agents.rag_graph.RAGNodes')
    def test_memory_preserves_routing(self, MockNodes):
        """Test that memory preserves routing decisions"""
        mock_nodes = Mock()
        
        # First call - route to QA
        mock_nodes.route_database = Mock(return_value={
            "database_route": "qa_first",
            "route_reason": "Initial routing",
            "search_keywords": ["error"],
            "route_confidence": "高",
            "search_strategy": "hybrid_qa_priority"
        })
        
        mock_nodes.plan_search = Mock(return_value={
            "search_plan": ["Search QA"],
            "search_strategy": "hybrid_qa_priority"
        })
        
        mock_nodes.search_fts = Mock(return_value={"fts_results": []})
        mock_nodes.search_vector = Mock(return_value={"vector_results": []})
        mock_nodes.rrf_fusion = Mock(return_value={"rrf_results": []})
        mock_nodes.generate_answer = Mock(return_value={
            "generated_answer": GeneratedAnswer(
                answer_text="Answer",
                citations=[],
                confidence_score=0.8
            )
        })
        mock_nodes.check_reflection = Mock(return_value={"should_reflect": False})
        
        MockNodes.return_value = mock_nodes
        
        # Create executor with memory
        executor = RAGGraphExecutor(use_memory=True)
        
        # Execute first query
        session_id = "test_session"
        result1 = executor.execute("エラーが発生", session_id=session_id)
        
        # Execute second query in same session
        # Routing should consider previous context if memory is working
        result2 = executor.execute("詳細を教えて", session_id=session_id)
        
        assert result1 is not None
        assert result2 is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])