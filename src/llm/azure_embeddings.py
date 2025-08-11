"""
Azure OpenAI Embeddings implementation
"""
import os
import logging
from typing import List, Optional, Dict, Any
import httpx
import numpy as np
from openai import AzureOpenAI
from src.core.config import get_settings

logger = logging.getLogger(__name__)

class AzureEmbeddingGenerator:
    """Generate embeddings using Azure OpenAI Service"""
    
    def __init__(self):
        self.settings = get_settings()
        self.client = self._initialize_client()
        self.model = self.settings.llm.azure_embed_model or "text-embedding-ada-002"
        self.deployment_name = self.settings.llm.azure_embed_deployment or "text-embedding"
        self.max_tokens = 8191  # Max tokens for embedding models
        logger.info(f"Initialized Azure Embedding with deployment: {self.deployment_name}")
        
        # Test the deployment exists
        self._test_deployment()
        
    def _initialize_client(self):
        """Initialize Azure OpenAI client"""
        azure_endpoint = self.settings.llm.azure_endpoint
        azure_api_key = self.settings.llm.azure_api_key
        azure_api_version = self.settings.llm.azure_api_version or "2024-02-01"
        
        if not azure_endpoint or not azure_api_key:
            raise ValueError("Azure endpoint and API key are required for Azure embeddings")

        # httpx client to handle proxies automatically from env vars
        http_client = httpx.Client()
        
        client = AzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=azure_api_key,
            api_version=azure_api_version,
            http_client=http_client
        )
        
        logger.info(f"Connected to Azure OpenAI at {azure_endpoint}")
        return client
    
    def _test_deployment(self):
        """Test if the deployment exists"""
        try:
            # Try a simple embedding to verify deployment
            response = self.client.embeddings.create(
                model=self.deployment_name,
                input="test"
            )
            logger.info(f"Azure deployment '{self.deployment_name}' verified successfully")
        except Exception as e:
            error_msg = str(e)
            if "DeploymentNotFound" in error_msg:
                logger.error(f"Azure deployment '{self.deployment_name}' not found")
                raise ValueError(f"Azure embedding deployment '{self.deployment_name}' does not exist. Please create it in Azure OpenAI Studio.")
            else:
                logger.error(f"Failed to verify Azure deployment: {e}")
                raise
    
    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding for a single text"""
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return None
        
        # Truncate if necessary
        text = self._truncate_text(text)
        
        try:
            response = self.client.embeddings.create(
                model=self.deployment_name,
                input=text
            )
            
            embedding = response.data[0].embedding
            logger.debug(f"Generated Azure embedding with dimension: {len(embedding)}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate Azure embedding: {e}")
            return None
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 20) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts in batches"""
        embeddings = []
        
        # Process in batches to avoid rate limits
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Truncate texts in batch
            batch = [self._truncate_text(text) for text in batch]
            
            # Filter out empty texts
            valid_texts = [text for text in batch if text and text.strip()]
            
            if not valid_texts:
                embeddings.extend([None] * len(batch))
                continue
            
            try:
                response = self.client.embeddings.create(
                    model=self.deployment_name,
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
                
                logger.info(f"Generated {len(valid_texts)} Azure embeddings in batch")
                
            except Exception as e:
                logger.error(f"Failed to generate batch Azure embeddings: {e}")
                embeddings.extend([None] * len(batch))
        
        return embeddings
    
    def _truncate_text(self, text: str, max_tokens: Optional[int] = None) -> str:
        """Truncate text to fit within token limit"""
        max_tokens = max_tokens or self.max_tokens
        
        # Simple character-based truncation (approximate)
        # Each token is roughly 4 characters on average
        max_chars = max_tokens * 4
        
        if len(text) <= max_chars:
            return text
        
        return text[:max_chars]
    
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
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model"""
        # Azure text-embedding-ada-002 produces 1536-dimensional vectors
        # text-embedding-3-small produces 1536-dimensional vectors
        # text-embedding-3-large produces 3072-dimensional vectors
        model_dimensions = {
            "text-embedding-ada-002": 1536,
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072
        }
        return model_dimensions.get(self.model, 1536)
