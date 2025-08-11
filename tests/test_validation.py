"""
Simple validation test script for XYZ System Helpdesk Agent
Run this to verify basic functionality
"""
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """Test that all modules can be imported"""
    print("Testing module imports...")
    
    try:
        # Core modules
        from src.core import settings, get_settings
        print("[OK] Core modules imported")
        
        # Database module
        from src.core.database import DatabaseManager, get_db_manager
        print("[OK] Database module imported")
        
        # Text processing
        from src.utils.text_processor import JapaneseTextProcessor, get_text_processor
        print("[OK] Text processor imported")
        
        # LLM modules
        from src.llm.embeddings import EmbeddingGenerator, get_embedding_generator
        from src.llm.answer_generator import AnswerGenerator, get_answer_generator
        print("[OK] LLM modules imported")
        
        # Ingestion modules
        from src.ingestion.document_loader import DocumentLoader
        from src.ingestion.ingestor import DocumentIngestor, create_ingestor
        print("[OK] Ingestion modules imported")
        
        # RAG modules
        from src.rag.search_engine import RAGSearchEngine, SearchResult, get_search_engine
        print("[OK] RAG modules imported")
        
        print("\n[SUCCESS] All module imports successful!")
        return True
        
    except ImportError as e:
        print(f"\n[ERROR] Import error: {e}")
        return False

def test_configuration():
    """Test configuration loading"""
    print("\nTesting configuration...")
    
    try:
        from src.core.config import Settings
        
        settings = Settings()
        print(f"[OK] App name: {settings.app_name}")
        print(f"[OK] Version: {settings.version}")
        print(f"[OK] Environment: {settings.environment}")
        print(f"[OK] LLM Provider: {settings.llm.provider}")
        print(f"[OK] Chat Model: {settings.llm.chat_model}")
        print(f"[OK] Embed Model: {settings.llm.embed_model}")
        print(f"[OK] Top-K: {settings.rag.top_k}")
        print(f"[OK] RRF-K: {settings.rag.rrf_k}")
        
        # Check if environment variables are needed
        if settings.llm.provider == "vertexai":
            if not settings.llm.vertex_project_id:
                print("\n[WARNING] VERTEX_PROJECT_ID not set")
            if not settings.llm.vertex_credentials_path and not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
                print("[WARNING] Google credentials not configured")
        elif settings.llm.provider == "openai":
            if not settings.llm.api_key:
                print("\n[WARNING] OPENAI_API_KEY not set")
        
        print("\n[SUCCESS] Configuration loaded successfully!")
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Configuration error: {e}")
        return False

def test_text_processing():
    """Test Japanese text processing"""
    print("\nTesting text processing...")
    
    try:
        from src.utils.text_processor import JapaneseTextProcessor
        
        processor = JapaneseTextProcessor()
        
        # Test normalization
        text = "ＸＹＺシステムのテスト"
        normalized = processor.normalize_text(text)
        print(f"[OK] Normalized: {text} -> {normalized}")
        
        # Test tokenization
        text = "パスワードをリセットする方法"
        tokens = processor.tokenize(text)
        print(f"[OK] Tokenized: {text} -> {tokens[:5]}...")
        
        # Test search tokens
        search_tokens = processor.generate_search_tokens(text)
        print(f"[OK] Search tokens: {search_tokens[:50]}...")
        
        # Test chunking
        long_text = "これはテストです。" * 100
        chunks = processor.chunk_text(long_text, chunk_size=100)
        print(f"[OK] Chunked {len(long_text)} chars into {len(chunks)} chunks")
        
        print("\n[SUCCESS] Text processing tests passed!")
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Text processing error: {e}")
        return False

def test_cli_commands():
    """Test CLI command availability"""
    print("\nTesting CLI commands...")
    
    try:
        import click
        from main import cli
        
        # Get all commands
        commands = cli.commands
        command_names = list(commands.keys())
        
        expected_commands = [
            'ask', 'ingest', 'ingest-dir', 'stats',
            'init-db', 'interactive', 'config'
        ]
        
        for cmd in expected_commands:
            if cmd in command_names:
                print(f"[OK] Command '{cmd}' available")
            else:
                print(f"[WARNING] Command '{cmd}' not found")
        
        print(f"\n[OK] Total commands available: {len(command_names)}")
        print(f"  Commands: {', '.join(command_names)}")
        
        print("\n[SUCCESS] CLI commands test passed!")
        return True
        
    except Exception as e:
        print(f"\n[ERROR] CLI test error: {e}")
        return False

def main():
    """Run all validation tests"""
    print("=" * 60)
    print("XYZ System Helpdesk Agent - Validation Tests")
    print("=" * 60)
    
    results = []
    
    # Run tests
    results.append(("Module Imports", test_imports()))
    results.append(("Configuration", test_configuration()))
    results.append(("Text Processing", test_text_processing()))
    results.append(("CLI Commands", test_cli_commands()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"{name:20} {status}")
        if result:
            passed += 1
        else:
            failed += 1
    
    print("-" * 60)
    print(f"Total: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("\n[SUCCESS] All validation tests passed!")
        return 0
    else:
        print(f"\n[WARNING] {failed} test(s) failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())