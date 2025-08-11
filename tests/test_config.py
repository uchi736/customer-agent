"""
Tests for configuration management
"""
import os
import pytest
from unittest.mock import patch
from src.core.config import Settings, LLMConfig, DatabaseConfig, RAGConfig

class TestConfig:
    """Test configuration settings"""
    
    def test_default_settings(self):
        """Test default settings initialization"""
        settings = Settings()
        assert settings.app_name == "XYZ System Helpdesk Agent"
        assert settings.version == "1.3.0"
        assert settings.environment == "development"
    
    def test_llm_config_defaults(self):
        """Test LLM configuration defaults"""
        config = LLMConfig()
        assert config.provider == "vertexai"
        assert config.chat_model == "gemini-2.0-flash-exp"
        assert config.embed_model == "text-embedding-004"
        assert config.temperature == 0.3
        assert config.max_tokens == 2000
        assert config.max_retries == 3
    
    def test_database_config_defaults(self):
        """Test database configuration defaults"""
        config = DatabaseConfig()
        assert config.schema == "rag_helpdesk"
        assert config.pool_size == 10
        assert config.statement_timeout == 30000
    
    def test_rag_config_defaults(self):
        """Test RAG configuration defaults"""
        config = RAGConfig()
        assert config.top_k == 3
        assert config.rrf_k == 60
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 200
    
    @patch.dict(os.environ, {
        'LLM_PROVIDER': 'vertexai',
        'VERTEX_PROJECT_ID': 'test-project',
        'VERTEX_LOCATION': 'us-central1',
        'TOP_K': '5',
        'RRF_K': '100'
    })
    def test_env_variable_loading(self):
        """Test loading configuration from environment variables"""
        settings = Settings()
        assert settings.llm.provider == 'vertexai'
        assert settings.llm.vertex_project_id == 'test-project'
        assert settings.llm.vertex_location == 'us-central1'
        assert settings.rag.top_k == 5
        assert settings.rag.rrf_k == 100
    
    def test_validation_vertex_ai_missing_project(self):
        """Test validation for Vertex AI without project ID"""
        settings = Settings()
        settings.llm.provider = "vertexai"
        settings.llm.vertex_project_id = None
        assert not settings.validate_configuration()
    
    def test_validation_openai_missing_key(self):
        """Test validation for OpenAI without API key"""
        settings = Settings()
        settings.llm.provider = "openai"
        settings.llm.api_key = None
        assert not settings.validate_configuration()
    
    def test_get_db_connection_string(self):
        """Test database connection string generation"""
        settings = Settings()
        settings.database.url = "postgresql://localhost/test"
        settings.database.statement_timeout = 5000
        
        conn_str = settings.get_db_connection_string()
        assert "statement_timeout=5000" in conn_str