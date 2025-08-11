"""
Embedding generation module for vector search
"""
import os
import logging
from typing import List, Optional, Dict, Any
import httpx
import numpy as np
from openai import OpenAI, AzureOpenAI
import tiktoken
from src.core.config import get_settings

logger = logging.getLogger(__name__)

# Import Azure embedding generator if available
try:
    from src.llm.azure_embeddings import AzureEmbeddingGenerator
    AZURE_EMBEDDINGS_AVAILABLE = True
except ImportError:
    AZURE_EMBEDDINGS_AVAILABLE = False

# Import Vertex AI embedding generator if available
try:
    from src.llm.vertex_embeddings import VertexEmbeddingGenerator
    VERTEX_AVAILABLE = True
except ImportError:
    VERTEX_AVAILABLE = False

# Import Gemini embeddings if available
try:
    from src.llm.gemini_embeddings import GeminiEmbeddingGenerator
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

class EmbeddingGenerator:
    """Generate embeddings using OpenAI or Azure OpenAI"""
    
    def __init__(self):
        self.settings = get_settings()
        self.client = self._initialize_client()
        self.model = self.settings.llm.embed_model
        self.encoding = tiktoken.encoding_for_model("text-embedding-ada-002")
        self.max_tokens = 8191  # Max tokens for ada-002
        
    def _initialize_client(self):
        """Initialize OpenAI or Azure OpenAI client"""
        if self.settings.llm.provider == "azure":
            if not self.settings.llm.azure_endpoint:
                raise ValueError("Azure endpoint is required for Azure provider")
            
            return AzureOpenAI(
                api_key=self.settings.llm.azure_api_key,
                azure_endpoint=self.settings.llm.azure_endpoint,
                api_version=self.settings.llm.azure_api_version
            )
        else:
            return OpenAI(
                api_key=self.settings.llm.api_key
            )
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.encoding.encode(text))
    
    def truncate_text(self, text: str, max_tokens: Optional[int] = None) -> str:
        """Truncate text to fit within token limit"""
        max_tokens = max_tokens or self.max_tokens
        tokens = self.encoding.encode(text)
        
        if len(tokens) <= max_tokens:
            return text
        
        truncated_tokens = tokens[:max_tokens]
        return self.encoding.decode(truncated_tokens)
    
    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding for a single text"""
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return None
        
        # Truncate if necessary
        text = self.truncate_text(text)
        
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            
            embedding = response.data[0].embedding
            logger.debug(f"Generated embedding with dimension: {len(embedding)}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return None
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 20) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts in batches"""
        embeddings = []
        
        # Process in batches to avoid rate limits
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Truncate texts in batch
            batch = [self.truncate_text(text) for text in batch]
            
            # Filter out empty texts
            valid_texts = [text for text in batch if text and text.strip()]
            
            if not valid_texts:
                embeddings.extend([None] * len(batch))
                continue
            
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=valid_texts
                )
                
                batch_embeddings = {
                    text: emb.embedding 
                    for text, emb in zip(valid_texts, response.data)
                }
                
                # Maintain order with None for empty texts
                for text in batch:
                    if text in batch_embeddings:
                        embeddings.append(batch_embeddings[text])
                    else:
                        embeddings.append(None)
                
                logger.info(f"Generated {len(valid_texts)} embeddings in batch")
                
            except Exception as e:
                logger.error(f"Failed to generate batch embeddings: {e}")
                embeddings.extend([None] * len(batch))
        
        return embeddings
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(similarity)
    
    def find_similar(self, 
                    query_embedding: List[float], 
                    embeddings: List[List[float]], 
                    top_k: int = 5,
                    threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Find most similar embeddings to query"""
        similarities = []
        
        for idx, embedding in enumerate(embeddings):
            if embedding is None:
                continue
            
            similarity = self.calculate_similarity(query_embedding, embedding)
            
            if similarity >= threshold:
                similarities.append({
                    'index': idx,
                    'similarity': similarity
                })
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        
        return similarities[:top_k]

class CachedEmbeddingGenerator(EmbeddingGenerator):
    """Embedding generator with caching support"""
    
    def __init__(self):
        # Don't call super().__init__() to avoid proxies error
        # Initialize attributes directly
        self.settings = get_settings()
        self.client = self._initialize_client()
        self.model = self.settings.llm.embed_model
        self.encoding = tiktoken.encoding_for_model("text-embedding-ada-002")
        self.max_tokens = 8191  # Max tokens for ada-002
        
        # Cache specific attributes
        self.cache: Dict[str, List[float]] = {}
        self.cache_hits = 0
        self.cache_misses = 0
    
    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding with caching"""
        if not text or not text.strip():
            return None
        
        # Check cache
        cache_key = self._get_cache_key(text)
        if cache_key in self.cache:
            self.cache_hits += 1
            logger.debug(f"Cache hit for embedding (hits: {self.cache_hits})")
            return self.cache[cache_key]
        
        # Generate new embedding
        self.cache_misses += 1
        embedding = super().generate_embedding(text)
        
        if embedding:
            self.cache[cache_key] = embedding
        
        return embedding
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        # Simple hash-based key (could use more sophisticated approach)
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()
    
    def clear_cache(self):
        """Clear embedding cache"""
        self.cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        logger.info("Embedding cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total_requests if total_requests > 0 else 0
        
        return {
            'cache_size': len(self.cache),
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate': hit_rate,
            'total_requests': total_requests
        }

# Global embedding generator instance
_embedding_generator = None

def get_embedding_generator() -> EmbeddingGenerator:
    """Get embedding generator instance"""
    global _embedding_generator
    
    # Force re-initialization to avoid stale cache
    _embedding_generator = None
    
    if _embedding_generator is None:
        settings = get_settings()
        
        # Try Azure embeddings first if configured and enabled
        use_azure = os.getenv("USE_AZURE_EMBEDDINGS", "false").lower() == "true"
        if use_azure and settings.llm.azure_endpoint and settings.llm.azure_api_key and AZURE_EMBEDDINGS_AVAILABLE:
            try:
                _embedding_generator = AzureEmbeddingGenerator()
                logger.info("Using Azure OpenAI embeddings")
            except Exception as e:
                logger.warning(f"Failed to initialize Azure embeddings: {e}")
                logger.info("Falling back to Vertex AI embeddings")
                _embedding_generator = None
        
        # Fallback to Vertex AI if Azure failed or not configured
        if _embedding_generator is None:
            if settings.llm.provider == "vertexai" and VERTEX_AVAILABLE:
                _embedding_generator = VertexEmbeddingGenerator()
                logger.info("Using Vertex AI embeddings")
            elif os.getenv("GOOGLE_API_KEY") and GEMINI_AVAILABLE:
                # Use Gemini if API key is available
                _embedding_generator = GeminiEmbeddingGenerator()
                logger.info("Using Gemini embeddings")
            elif settings.llm.provider == "vertexai" and GEMINI_AVAILABLE:
                # Use Gemini for Vertex AI as fallback
                _embedding_generator = GeminiEmbeddingGenerator()
                logger.info("Using Gemini embeddings (fallback)")
            elif settings.enable_cache:
                _embedding_generator = CachedEmbeddingGenerator()
                logger.info("Using cached OpenAI embeddings")
            else:
                _embedding_generator = EmbeddingGenerator()
                logger.info("Using OpenAI embeddings")
    return _embedding_generator
