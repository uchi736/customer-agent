"""
Vertex AI embedding generation module
"""
import logging
import os
from typing import List, Optional, Dict, Any
import numpy as np
from vertexai.language_models import TextEmbeddingModel, TextEmbeddingInput
import vertexai
from src.core.config import get_settings

logger = logging.getLogger(__name__)

class VertexEmbeddingGenerator:
    """Generate embeddings using Vertex AI"""
    
    def __init__(self):
        self.settings = get_settings()
        self._initialize_vertex()
        self.model_name = self.settings.llm.embed_model
        self.model = None
        self._initialize_model()
        
    def _initialize_vertex(self):
        """Initialize Vertex AI with credentials"""
        project_id = self.settings.llm.vertex_project_id
        location = self.settings.llm.vertex_location
        
        # Set credentials if provided
        if self.settings.llm.vertex_credentials_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.settings.llm.vertex_credentials_path
        
        vertexai.init(project=project_id, location=location)
        logger.info(f"Initialized Vertex AI - Project: {project_id}, Location: {location}")
    
    def _initialize_model(self):
        """Initialize the embedding model"""
        try:
            self.model = TextEmbeddingModel.from_pretrained(self.model_name)
            logger.info(f"Loaded embedding model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize embedding model: {e}")
            raise
    
    def generate_embedding(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> Optional[List[float]]:
        """
        Generate embedding for a single text
        
        Args:
            text: Text to embed
            task_type: Type of task (RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, etc.)
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return None
        
        try:
            # Create embedding input
            embedding_input = TextEmbeddingInput(text=text, task_type=task_type)
            
            # Generate embedding
            embeddings = self.model.get_embeddings([embedding_input])
            
            if embeddings and len(embeddings) > 0:
                embedding_vector = embeddings[0].values
                logger.debug(f"Generated embedding with dimension: {len(embedding_vector)}")
                return embedding_vector
            else:
                logger.warning("No embedding returned from model")
                return None
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return None
    
    def generate_embeddings_batch(self, 
                                 texts: List[str], 
                                 batch_size: int = 20,
                                 task_type: str = "RETRIEVAL_DOCUMENT") -> List[Optional[List[float]]]:
        """
        Generate embeddings for multiple texts in batches
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing
            task_type: Type of task for all texts
        """
        embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Filter out empty texts
            valid_inputs = []
            text_indices = []
            
            for idx, text in enumerate(batch):
                if text and text.strip():
                    valid_inputs.append(
                        TextEmbeddingInput(text=text, task_type=task_type)
                    )
                    text_indices.append(idx)
            
            if not valid_inputs:
                embeddings.extend([None] * len(batch))
                continue
            
            try:
                # Generate batch embeddings
                batch_embeddings = self.model.get_embeddings(valid_inputs)
                
                # Map embeddings back to original positions
                batch_results = [None] * len(batch)
                for idx, embedding in zip(text_indices, batch_embeddings):
                    batch_results[idx] = embedding.values
                
                embeddings.extend(batch_results)
                logger.info(f"Generated {len(valid_inputs)} embeddings in batch")
                
            except Exception as e:
                logger.error(f"Failed to generate batch embeddings: {e}")
                embeddings.extend([None] * len(batch))
        
        return embeddings
    
    def generate_query_embedding(self, query: str) -> Optional[List[float]]:
        """Generate embedding specifically for search queries"""
        return self.generate_embedding(query, task_type="RETRIEVAL_QUERY")
    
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