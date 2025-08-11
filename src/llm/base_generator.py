"""
Base classes for LLM answer generation
"""
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import time

from src.core.config import get_settings
from src.utils.error_handler import with_retry, LLMError, RetryConfig

logger = logging.getLogger(__name__)

@dataclass
class GeneratedAnswer:
    """Unified container for generated answers"""
    answer_text: str
    citations: List[Dict[str, Any]]
    confidence_score: float
    reflection_notes: Optional[str] = None
    reflection_count: int = 0
    processing_time: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'answer': self.answer_text,
            'citations': self.citations,
            'confidence_score': self.confidence_score,
            'reflection_notes': self.reflection_notes,
            'reflection_count': self.reflection_count,
            'processing_time': self.processing_time
        }

class BaseAnswerGenerator(ABC):
    """Abstract base class for all answer generators"""
    
    def __init__(self):
        self.settings = get_settings()
        self.temperature = self.settings.llm.temperature
        self.max_tokens = self.settings.llm.max_tokens
        self.enable_reflection = getattr(self.settings.rag, 'enable_reflection', True)
        self._initialize_client()
    
    @abstractmethod
    def _initialize_client(self):
        """Initialize the LLM client"""
        pass
    
    @abstractmethod
    def _call_llm(self, prompt: str, **kwargs) -> str:
        """Make a call to the LLM"""
        pass
    
    @with_retry(exceptions=(LLMError, Exception), config=RetryConfig(max_attempts=3))
    def generate_answer(
        self,
        query: str,
        search_results: List[Any],
        session_id: Optional[str] = None
    ) -> GeneratedAnswer:
        """
        Generate answer from search results
        
        Args:
            query: User question
            search_results: Retrieved documents
            session_id: Optional session ID for tracking
        
        Returns:
            Generated answer with citations
        """
        start_time = time.time()
        
        try:
            # Build context from search results
            context = self._build_context(search_results)
            
            # Generate initial answer
            answer_text = self._generate_initial_answer(query, context)
            
            # Extract citations
            citations = self._extract_citations(search_results[:3])
            
            # Calculate confidence
            confidence_score = self._calculate_confidence(search_results)
            
            # Apply reflection if enabled
            if self.enable_reflection and confidence_score < 0.7:
                answer_text, reflection_notes = self._reflect_and_improve(
                    query, answer_text, context
                )
                reflection_count = 1
            else:
                reflection_notes = None
                reflection_count = 0
            
            processing_time = time.time() - start_time
            
            return GeneratedAnswer(
                answer_text=answer_text,
                citations=citations,
                confidence_score=confidence_score,
                reflection_notes=reflection_notes,
                reflection_count=reflection_count,
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise LLMError(f"Failed to generate answer: {e}") from e
    
    def _build_context(self, search_results: List[Any]) -> str:
        """Build context string from search results"""
        if not search_results:
            return "No relevant information found."
        
        context_parts = []
        for i, result in enumerate(search_results[:5], 1):
            if hasattr(result, 'to_dict'):
                result_dict = result.to_dict()
            else:
                result_dict = result
            
            content = result_dict.get('content', '')
            title = result_dict.get('title', f'Document {i}')
            
            context_parts.append(f"[{i}] {title}:\n{content[:500]}...")
        
        return "\n\n".join(context_parts)
    
    def _generate_initial_answer(self, query: str, context: str) -> str:
        """Generate initial answer"""
        prompt = self._create_answer_prompt(query, context)
        return self._call_llm(prompt)
    
    def _create_answer_prompt(self, query: str, context: str) -> str:
        """Create the answer generation prompt"""
        return f"""Based on the following context, answer the user's question.
        
Context:
{context}

Question: {query}

Instructions:
1. Provide a clear, concise answer
2. Reference specific documents when possible
3. If information is incomplete, mention what's missing
4. Be helpful and professional

Answer:"""
    
    def _extract_citations(self, search_results: List[Any]) -> List[Dict[str, Any]]:
        """Extract citations from search results"""
        citations = []
        for result in search_results:
            if hasattr(result, 'to_dict'):
                result_dict = result.to_dict()
            else:
                result_dict = result
            
            citation = {
                'source_id': result_dict.get('doc_id', ''),
                'source_type': result_dict.get('source_type', 'unknown'),
                'title': result_dict.get('title', ''),
                'content_snippet': result_dict.get('content', '')[:200]
            }
            citations.append(citation)
        
        return citations
    
    def _calculate_confidence(self, search_results: List[Any]) -> float:
        """Calculate confidence score"""
        if not search_results:
            return 0.0
        
        # Simple confidence based on number and scores of results
        base_confidence = min(len(search_results) / 3, 1.0) * 0.5
        
        # Add score-based confidence
        avg_score = 0.0
        for result in search_results[:3]:
            if hasattr(result, 'score'):
                avg_score += result.score
            elif isinstance(result, dict):
                avg_score += result.get('score', 0.5)
        
        if search_results[:3]:
            avg_score /= len(search_results[:3])
        
        total_confidence = base_confidence + (avg_score * 0.5)
        return min(total_confidence, 1.0)
    
    def _reflect_and_improve(
        self,
        query: str,
        answer: str,
        context: str
    ) -> tuple[str, str]:
        """Reflect on and improve the answer"""
        reflection_prompt = f"""Review and improve this answer:

Question: {query}
Current Answer: {answer}
Context: {context}

Please:
1. Check if the answer fully addresses the question
2. Verify factual accuracy against the context
3. Improve clarity and completeness
4. Add any missing important information

Improved Answer:"""
        
        improved_answer = self._call_llm(reflection_prompt)
        reflection_notes = "Answer improved through reflection for better accuracy and completeness."
        
        return improved_answer, reflection_notes

class BasePlanGenerator(ABC):
    """Abstract base class for search plan generation"""
    
    def __init__(self):
        self.settings = get_settings()
        self.temperature = 0.3  # Lower temperature for more consistent planning
        self._initialize_client()
    
    @abstractmethod
    def _initialize_client(self):
        """Initialize the LLM client"""
        pass
    
    @abstractmethod
    def _call_llm(self, prompt: str, **kwargs) -> str:
        """Make a call to the LLM"""
        pass
    
    @with_retry(exceptions=(LLMError, Exception), config=RetryConfig(max_attempts=2))
    def generate_plan(self, query: str) -> Dict[str, Any]:
        """
        Generate a search plan for the query
        
        Args:
            query: User question
        
        Returns:
            Search plan with keywords and strategy
        """
        try:
            prompt = self._create_plan_prompt(query)
            response = self._call_llm(prompt)
            return self._parse_plan_response(response)
        except Exception as e:
            logger.error(f"Error generating plan: {e}")
            # Return default plan on error
            return {
                'keywords': [query],
                'search_strategy': 'hybrid',
                'steps': ['Search for relevant information']
            }
    
    def _create_plan_prompt(self, query: str) -> str:
        """Create planning prompt"""
        return f"""Analyze this question and create a search plan:

Question: {query}

Create a structured search plan with:
1. Key search terms (include Japanese if relevant)
2. Search strategy (hybrid/fts/vector)
3. 3-5 step plan

Format your response as:
KEYWORDS: term1, term2, term3
STRATEGY: hybrid
STEPS:
1. First step
2. Second step
3. Third step

Response:"""
    
    def _parse_plan_response(self, response: str) -> Dict[str, Any]:
        """Parse the plan response"""
        lines = response.split('\n')
        keywords = []
        strategy = 'hybrid'
        steps = []
        
        for line in lines:
            line = line.strip()
            if line.startswith('KEYWORDS:'):
                keywords = [k.strip() for k in line.replace('KEYWORDS:', '').split(',')]
            elif line.startswith('STRATEGY:'):
                strategy = line.replace('STRATEGY:', '').strip().lower()
                if strategy not in ['hybrid', 'fts', 'vector']:
                    strategy = 'hybrid'
            elif line and line[0].isdigit() and '.' in line:
                steps.append(line)
        
        # Ensure we have at least some keywords
        if not keywords:
            keywords = [response.split()[0] if response else 'search']
        
        return {
            'keywords': keywords,
            'search_strategy': strategy,
            'steps': steps or ['Search for relevant information']
        }