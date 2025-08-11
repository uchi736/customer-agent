"""
Google Gemini API embeddings implementation
"""
import os
import logging
from typing import List, Optional
import google.generativeai as genai
from src.core.config import get_settings

logger = logging.getLogger(__name__)

class GeminiEmbeddingGenerator:
    """Generate embeddings using Google Gemini API"""
    
    def __init__(self):
        self.settings = get_settings()
        self._initialize_gemini()
        
    def _initialize_gemini(self):
        """Initialize Gemini API with API key"""
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        genai.configure(api_key=api_key)
        self.model = 'models/text-embedding-004'
        logger.info(f"Initialized Gemini API with model: {self.model}")
    
    def generate_embedding(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> Optional[List[float]]:
        """Generate embedding for a single text"""
        try:
            # Gemini API uses different task types
            gemini_task_type = "retrieval_document" if "DOCUMENT" in task_type else "retrieval_query"
            
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type=gemini_task_type
            )
            
            return result['embedding']
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return None
    
    def generate_batch_embeddings(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts"""
        embeddings = []
        for text in texts:
            embedding = self.generate_embedding(text, task_type)
            embeddings.append(embedding)
        
        return embeddings