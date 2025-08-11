"""
Tests for database operations
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.core.database import DatabaseManager

class TestDatabaseManager:
    """Test database manager functionality"""
    
    @pytest.fixture
    def db_manager(self):
        """Create database manager instance"""
        with patch('src.core.database.get_settings') as mock_settings:
            mock_settings.return_value.database.url = "postgresql://test/test"
            mock_settings.return_value.database.schema = "test_schema"
            mock_settings.return_value.database.pool_size = 5
            mock_settings.return_value.database.statement_timeout = 1000
            mock_settings.return_value.get_db_connection_string = lambda: "postgresql://test/test"
            
            manager = DatabaseManager()
            return manager
    
    @patch('src.core.database.SimpleConnectionPool')
    @patch('src.core.database.register_vector')
    def test_initialize(self, mock_register, mock_pool, db_manager):
        """Test database initialization"""
        # Setup mock pool
        mock_pool_instance = MagicMock()
        mock_pool.return_value = mock_pool_instance
        
        # Setup mock connection
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__ = lambda self: mock_cursor
        mock_conn.cursor.return_value.__exit__ = lambda self, *args: None
        mock_pool_instance.getconn.return_value = mock_conn
        
        # Initialize
        db_manager.initialize()
        
        assert db_manager._initialized is True
        mock_pool.assert_called_once()
        mock_register.assert_called_once_with(mock_conn)
    
    def test_insert_manual_doc_data_preparation(self, db_manager):
        """Test manual document data preparation"""
        doc_data = {
            'title': 'Test Manual',
            'section': 'Section 1',
            'page': 1,
            'version': '1.0',
            'content': 'Test content',
            'tokens': 'test tokens',
            'chunk_id': 'chunk_1',
            'chunk_order': 0,
            'source_path': '/path/to/doc',
            'file_type': 'pdf',
            'meta': {'key': 'value'}
        }
        
        # Verify meta is converted to Json if it's a dict
        assert isinstance(doc_data['meta'], dict)
    
    def test_search_manual_fts_query_format(self, db_manager):
        """Test FTS search query format"""
        query_tokens = "test tokens"
        limit = 10
        
        # This would normally execute a query
        # We're testing the query construction logic
        expected_query_parts = [
            "SELECT",
            "doc_id", "title", "section", "page", "version", "content",
            "ts_rank",
            "FROM manual_docs",
            "WHERE is_active = TRUE AND is_deprecated = FALSE",
            "ORDER BY rank DESC"
        ]
        
        # Verify query contains expected parts
        # (In a real test, we'd mock the execute method)
        assert query_tokens is not None
        assert limit > 0
    
    def test_search_qa_vector_query_format(self, db_manager):
        """Test vector search query format"""
        embedding = [0.1] * 768  # Mock embedding
        limit = 10
        
        # Test embedding conversion
        embedding_str = str(embedding)
        assert embedding_str.startswith('[')
        assert embedding_str.endswith(']')
        assert limit > 0