"""
Tests for Japanese text processing
"""
import pytest
from src.utils.text_processor import JapaneseTextProcessor, TextStatistics

class TestJapaneseTextProcessor:
    """Test Japanese text processing functionality"""
    
    @pytest.fixture
    def processor(self):
        """Create text processor instance"""
        return JapaneseTextProcessor()
    
    def test_normalize_text(self, processor):
        """Test text normalization"""
        # Full-width to half-width conversion
        text = "ＸＹＺシステム　テスト"
        normalized = processor.normalize_text(text)
        assert "XYZ" in normalized
        
        # Remove extra whitespaces
        text = "これは    テスト    です"
        normalized = processor.normalize_text(text)
        assert "  " not in normalized
    
    def test_tokenize(self, processor):
        """Test Japanese tokenization"""
        text = "パスワードをリセットする方法を教えてください"
        tokens = processor.tokenize(text)
        
        assert len(tokens) > 0
        assert "パスワード" in tokens
        assert "リセット" in tokens
        assert "方法" in tokens
    
    def test_tokenize_with_stopwords(self, processor):
        """Test tokenization with stopword removal"""
        text = "これはテストです"
        tokens = processor.tokenize(text, remove_stopwords=True)
        
        # "これ" and "です" should be removed as stopwords
        assert "これ" not in tokens
        assert "テスト" in tokens
    
    def test_generate_search_tokens(self, processor):
        """Test search token generation"""
        text = "システムの使い方を教えてください"
        search_tokens = processor.generate_search_tokens(text)
        
        assert isinstance(search_tokens, str)
        assert "システム" in search_tokens
        assert "使い方" in search_tokens
    
    def test_extract_keywords(self, processor):
        """Test keyword extraction"""
        text = "パスワードリセット機能について、パスワードの変更方法を説明します。"
        keywords = processor.extract_keywords(text, max_keywords=3)
        
        assert len(keywords) <= 3
        assert all(isinstance(kw, tuple) for kw in keywords)
        assert all(len(kw) == 2 for kw in keywords)
        
        # Check that "パスワード" appears with high frequency
        keyword_words = [kw[0] for kw in keywords]
        assert "パスワード" in keyword_words
    
    def test_chunk_text(self, processor):
        """Test text chunking"""
        text = "これは最初の文です。" * 50  # Create a long text
        chunks = processor.chunk_text(text, chunk_size=100, overlap=20)
        
        assert len(chunks) > 1
        assert all('chunk_id' in chunk for chunk in chunks)
        assert all('text' in chunk for chunk in chunks)
        assert all('tokens' in chunk for chunk in chunks)
        assert all('size' in chunk for chunk in chunks)
        assert all('order' in chunk for chunk in chunks)
    
    def test_clean_for_llm(self, processor):
        """Test text cleaning for LLM input"""
        text = "テスト。。。https://example.com test@example.com"
        cleaned = processor.clean_for_llm(text)
        
        assert "。。。" not in cleaned
        assert "[URL]" in cleaned
        assert "[EMAIL]" in cleaned
    
    def test_expand_query(self, processor):
        """Test query expansion"""
        query = "パスワードリセット"
        expanded = processor.expand_query(query)
        
        assert len(expanded) >= 1
        assert query in expanded
        
        # Should include individual tokens if multi-word
        tokens = processor.tokenize(query)
        if len(tokens) > 1:
            for token in tokens:
                assert token in expanded

class TestTextStatistics:
    """Test text statistics calculation"""
    
    @pytest.fixture
    def processor(self):
        """Create text processor instance"""
        return JapaneseTextProcessor()
    
    def test_calculate_stats(self, processor):
        """Test statistics calculation"""
        text = "これは日本語のテストです。This is an English test."
        stats = TextStatistics.calculate_stats(text, processor)
        
        assert 'char_count' in stats
        assert 'token_count' in stats
        assert 'unique_tokens' in stats
        assert 'sentence_count' in stats
        assert 'has_japanese' in stats
        assert 'has_english' in stats
        assert 'is_mixed_language' in stats
        
        assert stats['has_japanese'] is True
        assert stats['has_english'] is True
        assert stats['is_mixed_language'] is True
        assert stats['sentence_count'] >= 2