"""
Google Gemini API answer generation implementation
"""
import os
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import google.generativeai as genai
from src.core.config import get_settings
from src.rag.search_engine import SearchResult

logger = logging.getLogger(__name__)

@dataclass
class GeneratedAnswer:
    """Container for generated answer with metadata"""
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

class GeminiAnswerGenerator:
    """Generate answers using Google Gemini API"""
    
    def __init__(self):
        self.settings = get_settings()
        self._initialize_gemini()
        
    def _initialize_gemini(self):
        """Initialize Gemini API with API key"""
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        genai.configure(api_key=api_key)
        
        # Configure the model
        self.model = genai.GenerativeModel(
            model_name=self.settings.llm.chat_model or 'gemini-2.0-flash-exp',
            generation_config={
                "temperature": self.settings.llm.temperature,
                "max_output_tokens": self.settings.llm.max_tokens,
            }
        )
        logger.info(f"Initialized Gemini API with model: {self.model.model_name}")
    
    def generate_answer(self, question: str, search_results: List[SearchResult]) -> GeneratedAnswer:
        """Generate answer based on search results"""
        try:
            # Prepare context from search results
            context_parts = []
            citations = []
            
            for i, result in enumerate(search_results[:3]):  # Use top 3 results
                context_parts.append(f"[資料{i+1}]\n{result.content}\n")
                citations.append({
                    'source': result.source_type,
                    'title': result.title,
                    'doc_id': result.doc_id
                })
            
            context = "\n".join(context_parts)
            
            # Create prompt
            prompt = f"""以下の資料を基に、質問に対して日本語で丁寧に回答してください。

質問: {question}

参考資料:
{context}

回答の際は:
1. 資料の内容に基づいて正確に回答
2. 該当する資料番号を[資料1]のように引用
3. 資料にない情報は推測せず、不明な場合はその旨を明記
"""
            
            # Generate response
            response = self.model.generate_content(prompt)
            
            return GeneratedAnswer(
                answer_text=response.text,
                citations=citations,
                confidence_score=0.85 if search_results else 0.3,
                reflection_count=0,
                processing_time=0.0
            )
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            return GeneratedAnswer(
                answer_text="申し訳ございません。回答の生成中にエラーが発生しました。",
                citations=[],
                confidence_score=0.0,
                reflection_count=0,
                processing_time=0.0
            )
    
    def generate_plan(self, question: str) -> Optional[List[str]]:
        """Generate a search plan for the question"""
        try:
            prompt = f"""質問に対する検索計画を3つのステップで生成してください。

質問: {question}

各ステップは簡潔に1行で記述してください。
例:
1. キーワードを抽出
2. 関連文書を検索
3. 回答を生成

計画:"""
            
            response = self.model.generate_content(prompt)
            
            # Parse the response into steps
            lines = response.text.strip().split('\n')
            steps = []
            for line in lines:
                # Remove numbering and clean up
                if line.strip():
                    step = line.strip()
                    if step[0].isdigit():
                        step = step[2:].strip() if len(step) > 2 else step
                    steps.append(step)
            
            return steps[:3] if steps else ["検索を実行", "結果を分析", "回答を生成"]
            
        except Exception as e:
            logger.error(f"Failed to generate plan: {e}")
            return None