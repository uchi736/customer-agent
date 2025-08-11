"""
Configuration management for XYZ System Helpdesk Agent
"""
import os
from typing import Optional, Dict, Any
from pathlib import Path
from pydantic import BaseModel, Field, validator
from pydantic_settings import BaseSettings

class LLMConfig(BaseModel):
    """LLM configuration"""
    provider: str = Field(default="vertexai", description="LLM provider (vertexai/openai/azure)")
    api_key: Optional[str] = Field(default=None, description="API key for LLM provider")
    azure_endpoint: Optional[str] = Field(default=None, description="Azure OpenAI endpoint")
    azure_api_key: Optional[str] = Field(default=None, description="Azure API key")
    azure_api_version: str = Field(default="2024-02-01", description="Azure API version")
    azure_embed_deployment: Optional[str] = Field(default=None, description="Azure embedding deployment name")
    azure_embed_model: Optional[str] = Field(default=None, description="Azure embedding model name")
    
    # Vertex AI specific
    vertex_project_id: Optional[str] = Field(default=None, description="GCP Project ID")
    vertex_location: str = Field(default="asia-northeast1", description="Vertex AI location")
    vertex_credentials_path: Optional[str] = Field(default=None, description="Path to service account JSON")
    
    # Model settings
    chat_model: str = Field(default="gemini-2.5-flash", description="Chat model name")
    embed_model: str = Field(default="text-embedding-ada-002", description="Embedding model name")
    temperature: float = Field(default=0.3, ge=0.0, le=2.0, description="LLM temperature")
    max_tokens: int = Field(default=2000, description="Maximum tokens for response")
    max_retries: int = Field(default=3, description="Maximum retries for LLM calls")
    timeout: int = Field(default=120, description="Timeout for LLM calls in seconds")

class DatabaseConfig(BaseModel):
    """PostgreSQL database configuration"""
    url: str = Field(default="postgresql://localhost/rag_helpdesk", description="Database URL")
    schema: str = Field(default="rag_helpdesk", description="Database schema")
    pool_size: int = Field(default=10, description="Connection pool size")
    max_overflow: int = Field(default=20, description="Maximum overflow connections")
    echo: bool = Field(default=False, description="Echo SQL statements")
    statement_timeout: int = Field(default=30000, description="Statement timeout in ms")
    
    @validator("url")
    def validate_url(cls, v):
        if not v:
            raise ValueError("Database URL is required")
        return v

class RAGConfig(BaseModel):
    """RAG search configuration"""
    top_k: int = Field(default=3, ge=1, le=10, description="Number of top results")
    rrf_k: int = Field(default=60, description="RRF constant for hybrid ranking")
    chunk_size: int = Field(default=1000, description="Text chunk size in characters")
    chunk_overlap: int = Field(default=200, description="Chunk overlap in characters")
    min_relevance_score: float = Field(default=0.7, description="Minimum relevance score")
    enable_reranking: bool = Field(default=True, description="Enable result reranking")
    search_timeout: int = Field(default=30, description="Search timeout in seconds")

class IngestionConfig(BaseModel):
    """Data ingestion configuration"""
    manual_dir: Path = Field(default=Path("data/manuals"), description="Manual documents directory")
    qa_dir: Path = Field(default=Path("data/qa"), description="QA data directory")
    batch_size: int = Field(default=100, description="Batch size for ingestion")
    max_file_size_mb: int = Field(default=50, description="Maximum file size in MB")
    supported_formats: list = Field(
        default=["pdf", "html", "txt", "csv", "json"],
        description="Supported file formats"
    )
    enable_ocr: bool = Field(default=False, description="Enable OCR for PDFs")

class LoggingConfig(BaseModel):
    """Logging configuration"""
    level: str = Field(default="INFO", description="Logging level")
    format: str = Field(default="json", description="Log format (json/text)")
    log_dir: Path = Field(default=Path("logs"), description="Log directory")
    max_bytes: int = Field(default=10485760, description="Max log file size (10MB)")
    backup_count: int = Field(default=5, description="Number of backup files")
    enable_metrics: bool = Field(default=True, description="Enable metrics collection")

class Settings(BaseSettings):
    """Main application settings"""
    
    # Application metadata
    app_name: str = "XYZ System Helpdesk Agent"
    version: str = "1.3.0"
    environment: str = Field(default="development", description="Environment (dev/staging/prod)")
    debug: bool = Field(default=False, description="Debug mode")
    
    # Component configurations
    llm: LLMConfig = LLMConfig()
    database: DatabaseConfig = DatabaseConfig()
    rag: RAGConfig = RAGConfig()
    ingestion: IngestionConfig = IngestionConfig()
    logging: LoggingConfig = LoggingConfig()
    
    # Feature flags
    enable_reflection: bool = Field(default=True, description="Enable answer reflection")
    enable_cache: bool = Field(default=True, description="Enable result caching")
    enable_feedback: bool = Field(default=True, description="Enable user feedback")
    maintenance_mode: bool = Field(default=False, description="Maintenance mode")
    
    class Config:
        env_file = ".env"
        env_nested_delimiter = "__"
        case_sensitive = False
        extra = "ignore"  # Ignore extra environment variables
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._load_from_env()
        self._validate_paths()
    
    def _load_from_env(self):
        """Load configuration from environment variables"""
        # Provider setting
        if provider := os.getenv("LLM_PROVIDER"):
            self.llm.provider = provider
        
        # Vertex AI settings
        if self.llm.provider == "vertexai":
            # Try VERTEX_PROJECT_ID first, then GOOGLE_CLOUD_PROJECT
            if project_id := os.getenv("VERTEX_PROJECT_ID"):
                self.llm.vertex_project_id = project_id
            elif project_id := os.getenv("GOOGLE_CLOUD_PROJECT"):
                self.llm.vertex_project_id = project_id
            if location := os.getenv("VERTEX_LOCATION"):
                self.llm.vertex_location = location
            if creds_path := os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
                self.llm.vertex_credentials_path = creds_path
        # OpenAI settings
        elif api_key := os.getenv("OPENAI_API_KEY"):
            # Only set provider to openai if not already set
            if not os.getenv("LLM_PROVIDER"):
                self.llm.provider = "openai"
            self.llm.api_key = api_key
        # Azure settings
        if api_key := os.getenv("AZURE_OPENAI_API_KEY"):
            self.llm.azure_api_key = api_key
            # If provider is azure, also set api_key for backward compatibility
            if self.llm.provider == "azure":
                self.llm.api_key = api_key
            if endpoint := os.getenv("AZURE_OPENAI_ENDPOINT"):
                self.llm.azure_endpoint = endpoint
            if embed_deployment := os.getenv("AZURE_EMBED_DEPLOYMENT"):
                self.llm.azure_embed_deployment = embed_deployment
            if embed_model := os.getenv("AZURE_EMBED_MODEL"):
                self.llm.azure_embed_model = embed_model
        
        if model := os.getenv("CHAT_MODEL"):
            self.llm.chat_model = model
        if model := os.getenv("EMBED_MODEL"):
            self.llm.embed_model = model
        
        # Database settings
        if db_url := os.getenv("PG_URL"):
            self.database.url = db_url
        if schema := os.getenv("PG_SCHEMA"):
            self.database.schema = schema
        
        # RAG settings
        if top_k := os.getenv("TOP_K"):
            self.rag.top_k = int(top_k)
        if rrf_k := os.getenv("RRF_K"):
            self.rag.rrf_k = int(rrf_k)
    
    def _validate_paths(self):
        """Ensure required directories exist"""
        for path in [
            self.ingestion.manual_dir,
            self.ingestion.qa_dir,
            self.logging.log_dir
        ]:
            path.mkdir(parents=True, exist_ok=True)
    
    def get_llm_client_kwargs(self) -> Dict[str, Any]:
        """Get kwargs for LLM client initialization"""
        kwargs = {
            "api_key": self.llm.api_key,
            "timeout": self.llm.timeout,
            "max_retries": self.llm.max_retries,
        }
        
        if self.llm.provider == "azure":
            kwargs.update({
                "azure_endpoint": self.llm.azure_endpoint,
                "api_version": self.llm.azure_api_version,
            })
        
        return kwargs
    
    def get_db_connection_string(self) -> str:
        """Get database connection string with parameters"""
        # For now, just return the base URL without extra parameters
        # PostgreSQL connection strings with options parameter can be tricky
        return self.database.url
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary (excluding sensitive data)"""
        data = self.dict()
        # Remove sensitive information
        if "llm" in data and "api_key" in data["llm"]:
            data["llm"]["api_key"] = "***" if data["llm"]["api_key"] else None
        return data
    
    def validate_configuration(self) -> bool:
        """Validate configuration completeness"""
        errors = []
        
        if self.llm.provider == "vertexai":
            if not self.llm.vertex_project_id:
                errors.append("Vertex AI project ID is not configured")
            if not self.llm.vertex_credentials_path and not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
                errors.append("Google Application Credentials not configured")
        elif self.llm.provider in ["openai", "azure"]:
            if not self.llm.api_key:
                errors.append("LLM API key is not configured")
            if self.llm.provider == "azure" and not self.llm.azure_endpoint:
                errors.append("Azure endpoint is required for Azure provider")
        
        if not self.database.url:
            errors.append("Database URL is not configured")
        
        if errors:
            for error in errors:
                print(f"Configuration error: {error}")
            return False
        
        return True

# Global settings instance
settings = Settings()

# Convenience exports
def get_settings() -> Settings:
    """Get current settings instance"""
    return settings

def reload_settings():
    """Reload settings from environment"""
    global settings
    settings = Settings()
    return settings
