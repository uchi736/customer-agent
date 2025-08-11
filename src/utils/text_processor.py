"""
Text processing utilities for Japanese text analysis
"""
import re
import unicodedata
import uuid
from typing import List, Dict, Any, Optional, Tuple
from janome.tokenizer import Tokenizer
from janome.analyzer import Analyzer
from janome.tokenfilter import POSKeepFilter, CompoundNounFilter, LowerCaseFilter
import logging

logger = logging.getLogger(__name__)

class JapaneseTextProcessor:
    """Japanese text processing with morphological analysis"""
    
    def __init__(self):
        # Initialize Janome tokenizer
        self.tokenizer = Tokenizer()
        
        # Setup analyzer with filters
        # Keep nouns, verbs, and adjectives for better search
        token_filters = [
            POSKeepFilter(['名詞', '動詞', '形容詞', '副詞']),
            CompoundNounFilter(),
            LowerCaseFilter()
        ]
        self.analyzer = Analyzer(tokenizer=self.tokenizer, token_filters=token_filters)
        
        # Stopwords (Japanese)
        self.stopwords = set([
            'これ', 'それ', 'あれ', 'この', 'その', 'あの', 'ここ', 'そこ', 'あそこ',
            'こちら', 'そちら', 'あちら', 'どこ', 'だれ', 'なに', 'なん', 'いつ',
            'どう', 'どんな', 'どの', 'です', 'ます', 'ました', 'でした', 'だ', 'である',
            'する', 'した', 'している', 'される', 'された', 'させる', 'させた',
            'ある', 'あった', 'ない', 'なかった', 'いる', 'いた', 'いない', 'いなかった'
        ])
    
    def normalize_text(self, text: str) -> str:
        """Normalize Japanese text"""
        if not text:
            return ""
        
        # NFKC normalization (full-width to half-width, etc.)
        text = unicodedata.normalize('NFKC', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove control characters
        text = ''.join(char for char in text if not unicodedata.category(char).startswith('C'))
        
        return text.strip()
    
    def tokenize(self, text: str, remove_stopwords: bool = True) -> List[str]:
        """Tokenize Japanese text into words"""
        text = self.normalize_text(text)
        
        if not text:
            return []
        
        tokens = []
        for token in self.analyzer.analyze(text):
            word = token.surface
            if remove_stopwords and word in self.stopwords:
                continue
            if len(word) > 1:  # Skip single characters
                tokens.append(word)
        
        return tokens
    
    def generate_search_tokens(self, text: str) -> str:
        """Generate space-separated tokens for FTS indexing"""
        tokens = self.tokenize(text, remove_stopwords=True)
        return ' '.join(tokens)
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """Extract keywords with importance scores"""
        text = self.normalize_text(text)
        
        if not text:
            return []
        
        # Count word frequencies
        word_freq = {}
        tokens = self.tokenize(text, remove_stopwords=True)
        
        for token in tokens:
            word_freq[token] = word_freq.get(token, 0) + 1
        
        # Calculate TF scores
        total_words = len(tokens)
        keywords = []
        
        for word, freq in word_freq.items():
            tf_score = freq / total_words if total_words > 0 else 0
            keywords.append((word, tf_score))
        
        # Sort by score and return top keywords
        keywords.sort(key=lambda x: x[1], reverse=True)
        return keywords[:max_keywords]
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks for processing
        Tries to break at sentence boundaries when possible
        """
        text = self.normalize_text(text)
        
        if not text:
            return []
        
        # Split by sentences (Japanese sentence endings)
        sentence_endings = re.compile(r'[。！？\n]+')
        sentences = sentence_endings.split(text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_id = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If single sentence is too large, split it
            if sentence_size > chunk_size:
                # Split large sentence into smaller parts
                words = sentence.split()
                temp_chunk = []
                temp_size = 0
                
                for word in words:
                    word_size = len(word) + 1  # +1 for space
                    if temp_size + word_size > chunk_size and temp_chunk:
                        chunk_text = ' '.join(temp_chunk)
                        chunks.append({
                            'chunk_id': str(uuid.uuid4()),
                            'text': chunk_text,
                            'tokens': self.generate_search_tokens(chunk_text),
                            'size': len(chunk_text),
                            'order': chunk_id
                        })
                        chunk_id += 1
                        
                        # Start new chunk with overlap
                        overlap_words = temp_chunk[-overlap//10:] if overlap > 0 else []
                        temp_chunk = overlap_words + [word]
                        temp_size = sum(len(w) + 1 for w in temp_chunk)
                    else:
                        temp_chunk.append(word)
                        temp_size += word_size
                
                if temp_chunk:
                    current_chunk.extend(temp_chunk)
                    current_size += temp_size
            
            # Add sentence to current chunk
            elif current_size + sentence_size <= chunk_size:
                current_chunk.append(sentence)
                current_size += sentence_size
            
            # Current chunk is full, save it
            else:
                if current_chunk:
                    chunk_text = '。'.join(current_chunk) + '。'
                    chunks.append({
                        'chunk_id': str(uuid.uuid4()),
                        'text': chunk_text,
                        'tokens': self.generate_search_tokens(chunk_text),
                        'size': len(chunk_text),
                        'order': chunk_id
                    })
                    chunk_id += 1
                
                # Start new chunk with overlap
                if overlap > 0 and current_chunk:
                    # Keep last sentences for overlap
                    overlap_sentences = current_chunk[-2:] if len(current_chunk) > 2 else current_chunk[-1:]
                    current_chunk = overlap_sentences + [sentence]
                    current_size = sum(len(s) for s in current_chunk)
                else:
                    current_chunk = [sentence]
                    current_size = sentence_size
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = '。'.join(current_chunk)
            if not chunk_text.endswith('。'):
                chunk_text += '。'
            chunks.append({
                'chunk_id': str(uuid.uuid4()),
                'text': chunk_text,
                'tokens': self.generate_search_tokens(chunk_text),
                'size': len(chunk_text),
                'order': chunk_id
            })
        
        return chunks
    
    def clean_for_llm(self, text: str, max_length: Optional[int] = None) -> str:
        """Clean and prepare text for LLM input"""
        text = self.normalize_text(text)
        
        if not text:
            return ""
        
        # Remove redundant punctuation
        text = re.sub(r'([。！？])\1+', r'\1', text)
        
        # Remove URLs (optional, keep if needed)
        text = re.sub(r'https?://\S+', '[URL]', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '[EMAIL]', text)
        
        # Limit length if specified
        if max_length and len(text) > max_length:
            text = text[:max_length] + "..."
        
        return text
    
    def expand_query(self, query: str) -> List[str]:
        """Expand query with synonyms and variations"""
        normalized = self.normalize_text(query)
        tokens = self.tokenize(normalized)
        
        # Add original query
        expanded = [normalized]
        
        # Add individual tokens
        if len(tokens) > 1:
            expanded.extend(tokens)
        
        # Add common variations (can be extended with synonym dictionary)
        variations = []
        for token in tokens:
            # Example: Add hiragana/katakana variations
            if re.match(r'^[ァ-ヴー]+$', token):  # Katakana
                # Could convert to hiragana if needed
                variations.append(token)
            elif re.match(r'^[ぁ-ん]+$', token):  # Hiragana
                # Could convert to katakana if needed
                variations.append(token)
        
        expanded.extend(variations)
        
        # Remove duplicates while preserving order
        seen = set()
        result = []
        for item in expanded:
            if item not in seen:
                seen.add(item)
                result.append(item)
        
        return result

class TextStatistics:
    """Calculate text statistics for monitoring"""
    
    @staticmethod
    def calculate_stats(text: str, processor: JapaneseTextProcessor) -> Dict[str, Any]:
        """Calculate various text statistics"""
        normalized = processor.normalize_text(text)
        tokens = processor.tokenize(normalized)
        
        # Character counts
        char_count = len(normalized)
        char_no_space = len(normalized.replace(' ', ''))
        
        # Token statistics
        token_count = len(tokens)
        unique_tokens = len(set(tokens))
        
        # Sentence count (rough estimate)
        sentence_count = len(re.findall(r'[。！？\n]+', normalized))
        
        # Language detection (simple)
        has_japanese = bool(re.search(r'[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]', normalized))
        has_english = bool(re.search(r'[a-zA-Z]', normalized))
        
        return {
            'char_count': char_count,
            'char_no_space': char_no_space,
            'token_count': token_count,
            'unique_tokens': unique_tokens,
            'sentence_count': sentence_count,
            'avg_token_length': sum(len(t) for t in tokens) / token_count if token_count > 0 else 0,
            'lexical_diversity': unique_tokens / token_count if token_count > 0 else 0,
            'has_japanese': has_japanese,
            'has_english': has_english,
            'is_mixed_language': has_japanese and has_english
        }

# Global processor instance
text_processor = JapaneseTextProcessor()

def get_text_processor() -> JapaneseTextProcessor:
    """Get text processor instance"""
    return text_processor