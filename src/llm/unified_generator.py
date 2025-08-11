"""
Unified answer generator that supports multiple LLM providers
"""
import logging
from typing import Optional
from openai import OpenAI, AzureOpenAI

from src.llm.base_generator import BaseAnswerGenerator, BasePlanGenerator
from src.core.config import get_settings
from src.utils.error_handler import LLMError

logger = logging.getLogger(__name__)

# Import provider-specific implementations
try:
    from google.cloud import aiplatform
    from vertexai.generative_models import GenerativeModel
    VERTEX_AVAILABLE = True
except ImportError:
    VERTEX_AVAILABLE = False
    logger.debug("Vertex AI not available")

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logger.debug("Gemini API not available")


class UnifiedAnswerGenerator(BaseAnswerGenerator):
    """Unified answer generator supporting multiple providers"""
    
    def _initialize_client(self):
        """Initialize the appropriate LLM client based on provider"""
        provider = self.settings.llm.provider
        
        if provider == "azure":
            if not self.settings.llm.azure_endpoint:
                raise ValueError("Azure endpoint is required for Azure provider")
            
            self.client = AzureOpenAI(
                api_key=self.settings.llm.azure_api_key,
                azure_endpoint=self.settings.llm.azure_endpoint,
                api_version=self.settings.llm.azure_api_version
            )
            self.model = self.settings.llm.chat_model
            self.provider = "azure"
            
        elif provider == "openai":
            self.client = OpenAI(api_key=self.settings.llm.api_key)
            self.model = self.settings.llm.chat_model
            self.provider = "openai"
            
        elif provider == "vertexai" and VERTEX_AVAILABLE:
            # Initialize Vertex AI
            project_id = self.settings.llm.vertex_project_id
            location = self.settings.llm.vertex_location
            
            if not project_id:
                raise ValueError("Vertex AI project ID is required")
            
            aiplatform.init(project=project_id, location=location)
            self.client = GenerativeModel(self.settings.llm.chat_model)
            self.model = self.settings.llm.chat_model
            self.provider = "vertexai"
            
        elif provider == "gemini" and GEMINI_AVAILABLE:
            # Initialize Gemini
            genai.configure(api_key=self.settings.llm.gemini_api_key)
            self.client = genai.GenerativeModel(self.settings.llm.chat_model)
            self.model = self.settings.llm.chat_model
            self.provider = "gemini"
            
        else:
            raise ValueError(f"Unsupported or unavailable provider: {provider}")
    
    def _call_llm(self, prompt: str, **kwargs) -> str:
        """Make a call to the LLM based on provider"""
        try:
            if self.provider in ["azure", "openai"]:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=kwargs.get('temperature', self.temperature),
                    max_tokens=kwargs.get('max_tokens', self.max_tokens)
                )
                return response.choices[0].message.content
                
            elif self.provider == "vertexai":
                response = self.client.generate_content(
                    prompt,
                    generation_config={
                        "temperature": kwargs.get('temperature', self.temperature),
                        "max_output_tokens": kwargs.get('max_tokens', self.max_tokens),
                    }
                )
                return response.text
                
            elif self.provider == "gemini":
                response = self.client.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=kwargs.get('temperature', self.temperature),
                        max_output_tokens=kwargs.get('max_tokens', self.max_tokens)
                    )
                )
                return response.text
                
            else:
                raise ValueError(f"Unknown provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Error calling {self.provider} LLM: {e}")
            raise LLMError(f"LLM call failed: {e}") from e


class UnifiedPlanGenerator(BasePlanGenerator):
    """Unified plan generator supporting multiple providers"""
    
    def _initialize_client(self):
        """Initialize the appropriate LLM client"""
        provider = self.settings.llm.provider
        
        if provider == "azure":
            self.client = AzureOpenAI(
                api_key=self.settings.llm.azure_api_key,
                azure_endpoint=self.settings.llm.azure_endpoint,
                api_version=self.settings.llm.azure_api_version
            )
            self.model = self.settings.llm.chat_model
            self.provider = "azure"
            
        elif provider == "openai":
            self.client = OpenAI(api_key=self.settings.llm.api_key)
            self.model = self.settings.llm.chat_model
            self.provider = "openai"
            
        elif provider == "vertexai" and VERTEX_AVAILABLE:
            project_id = self.settings.llm.vertex_project_id
            location = self.settings.llm.vertex_location
            
            if not project_id:
                raise ValueError("Vertex AI project ID is required")
            
            aiplatform.init(project=project_id, location=location)
            self.client = GenerativeModel(self.settings.llm.chat_model)
            self.provider = "vertexai"
            
        elif provider == "gemini" and GEMINI_AVAILABLE:
            genai.configure(api_key=self.settings.llm.gemini_api_key)
            self.client = genai.GenerativeModel(self.settings.llm.chat_model)
            self.provider = "gemini"
            
        else:
            raise ValueError(f"Unsupported or unavailable provider: {provider}")
    
    def _call_llm(self, prompt: str, **kwargs) -> str:
        """Make a call to the LLM for planning"""
        try:
            if self.provider in ["azure", "openai"]:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a search planning assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=500  # Smaller for planning
                )
                return response.choices[0].message.content
                
            elif self.provider == "vertexai":
                response = self.client.generate_content(
                    prompt,
                    generation_config={
                        "temperature": self.temperature,
                        "max_output_tokens": 500,
                    }
                )
                return response.text
                
            elif self.provider == "gemini":
                response = self.client.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=self.temperature,
                        max_output_tokens=500
                    )
                )
                return response.text
                
            else:
                raise ValueError(f"Unknown provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Error calling {self.provider} for planning: {e}")
            raise LLMError(f"Planning LLM call failed: {e}") from e


# Factory functions for backward compatibility
def get_answer_generator() -> BaseAnswerGenerator:
    """Factory function to get the appropriate answer generator"""
    settings = get_settings()
    provider = settings.llm.provider
    
    # Try to use provider-specific implementations if they exist
    # Otherwise, use the unified generator
    
    if provider == "vertexai" and VERTEX_AVAILABLE:
        try:
            from src.llm.vertex_answer_generator import VertexAnswerGenerator
            logger.info("Using Vertex AI specific answer generator")
            return VertexAnswerGenerator()
        except ImportError:
            pass
    
    if provider == "gemini" and GEMINI_AVAILABLE:
        try:
            from src.llm.gemini_answer_generator import GeminiAnswerGenerator
            logger.info("Using Gemini specific answer generator")
            return GeminiAnswerGenerator()
        except ImportError:
            pass
    
    # Default to unified generator
    logger.info(f"Using unified answer generator for {provider}")
    return UnifiedAnswerGenerator()


def get_plan_generator() -> BasePlanGenerator:
    """Factory function to get the appropriate plan generator"""
    settings = get_settings()
    provider = settings.llm.provider
    
    # Try to use provider-specific implementations
    if provider == "vertexai" and VERTEX_AVAILABLE:
        try:
            from src.llm.vertex_answer_generator import VertexPlanGenerator
            logger.info("Using Vertex AI specific plan generator")
            return VertexPlanGenerator()
        except ImportError:
            pass
    
    # Default to unified generator
    logger.info(f"Using unified plan generator for {provider}")
    return UnifiedPlanGenerator()