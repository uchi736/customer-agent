"""
LLM-based answer generation with reflection capability
"""
import os
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import json

from openai import OpenAI, AzureOpenAI
from src.core.config import get_settings
from src.rag.search_engine import SearchResult

logger = logging.getLogger(__name__)

# Import Vertex AI answer generator if available
try:
    from src.llm.vertex_answer_generator import VertexAnswerGenerator, VertexPlanGenerator
    VERTEX_AVAILABLE = True
except ImportError as e:
    VERTEX_AVAILABLE = False
    logger.debug(f"Vertex AI not available: {e}")

# Import Gemini answer generator if available
try:
    from src.llm.gemini_answer_generator import GeminiAnswerGenerator
    GEMINI_AVAILABLE = True
except ImportError as e:
    GEMINI_AVAILABLE = False
    logger.debug(f"Gemini API not available: {e}")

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

class AnswerGenerator:
    """Generate answers using LLM with context from search results"""
    
    def __init__(self):
        self.settings = get_settings()
        self.client = self._initialize_client()
        self.model = self.settings.llm.chat_model
        self.temperature = self.settings.llm.temperature
        self.max_tokens = self.settings.llm.max_tokens
    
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
    
    def generate_answer(self, 
                       query: str, 
                       search_results: List[SearchResult],
                       enable_reflection: Optional[bool] = None) -> GeneratedAnswer:
        """
        Generate answer based on query and search results
        
        Args:
            query: User's question
            search_results: Retrieved context from RAG
            enable_reflection: Whether to enable self-reflection
        """
        start_time = datetime.now()
        enable_reflection = enable_reflection if enable_reflection is not None else self.settings.enable_reflection
        
        # Prepare context from search results
        context = self._prepare_context(search_results)
        
        # Generate initial answer
        answer_text, confidence = self._generate_initial_answer(query, context, search_results)
        
        # Create citations
        citations = self._create_citations(search_results)
        
        # Apply reflection if enabled and confidence is low
        reflection_notes = None
        reflection_count = 0
        
        if enable_reflection and confidence < 0.8:
            answer_text, reflection_notes, reflection_count, confidence = self._apply_reflection(
                query, answer_text, context, search_results, confidence
            )
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return GeneratedAnswer(
            answer_text=answer_text,
            citations=citations,
            confidence_score=confidence,
            reflection_notes=reflection_notes,
            reflection_count=reflection_count,
            processing_time=processing_time
        )
    
    def _prepare_context(self, search_results: List[SearchResult]) -> str:
        """Prepare context from search results"""
        if not search_results:
            return "関連する情報が見つかりませんでした。"
        
        context_parts = []
        for result in search_results:
            if result.source_type == 'manual':
                source_label = f"マニュアル「{result.title or 'No title'}」"
                if result.metadata.get('section'):
                    source_label += f" - {result.metadata['section']}"
            else:  # qa
                source_label = f"QA（{result.metadata.get('category', 'General')}）"
            
            context_parts.append(f"""
情報源: {source_label}
内容: {result.content}
""")
        
        return "\n---\n".join(context_parts)
    
    def _generate_initial_answer(self, 
                                query: str, 
                                context: str,
                                search_results: List[SearchResult]) -> Tuple[str, float]:
        """Generate initial answer using LLM"""
        
        system_prompt = """あなたはXYZシステムのヘルプデスクエージェントです。
提供された情報源を基に、ユーザーの質問に対して正確で役立つ回答を生成してください。

回答の原則:
1. 丁寧で簡潔な日本語で回答する
2. 手順がある場合は箇条書きで明確に示す
3. 根拠となる情報源から逸脱しない
4. 不確実な情報は推測せず、その旨を明記する
5. 必要に応じて注意事項や補足情報を追加する"""

        user_prompt = f"""以下の情報源を参考に、ユーザーの質問に回答してください。

【ユーザーの質問】
{query}

【参考情報】
{context}

【回答要件】
- 質問に直接答える
- 根拠に基づいた正確な情報のみを提供
- 手順がある場合は番号付きリストで示す
- 重要な注意事項があれば明記する"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            answer = response.choices[0].message.content
            
            # Calculate confidence based on search results quality
            confidence = self._calculate_confidence(search_results, answer)
            
            return answer, confidence
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            return "申し訳ございません。回答の生成中にエラーが発生しました。", 0.0
    
    def _calculate_confidence(self, search_results: List[SearchResult], answer: str) -> float:
        """Calculate confidence score for the answer"""
        if not search_results:
            return 0.0
        
        # Base confidence on search result scores
        avg_score = sum(r.score for r in search_results) / len(search_results)
        
        # Adjust based on result count
        result_factor = min(len(search_results) / 3, 1.0)  # Max confidence with 3+ results
        
        # Check if answer seems complete
        answer_length_factor = min(len(answer) / 100, 1.0)  # Reasonable answer length
        
        # Combined confidence
        confidence = (avg_score * 0.5 + result_factor * 0.3 + answer_length_factor * 0.2)
        
        return min(confidence, 1.0)
    
    def _apply_reflection(self, 
                         query: str, 
                         initial_answer: str,
                         context: str,
                         search_results: List[SearchResult],
                         initial_confidence: float) -> Tuple[str, str, int, float]:
        """Apply self-reflection to improve answer quality"""
        
        reflection_prompt = f"""以下の回答を評価し、必要に応じて改善してください。

【質問】
{query}

【生成された回答】
{initial_answer}

【評価基準】
1. 質問に対して適切に答えているか
2. 提供された情報源と整合性があるか
3. 重要な情報が漏れていないか
4. 誤解を招く表現がないか
5. より明確で分かりやすい表現にできるか

【改善が必要な場合】
- 具体的な改善点を指摘
- 改善版の回答を提供

JSON形式で以下の情報を返してください:
{{
    "needs_improvement": true/false,
    "improvement_notes": "改善点の説明",
    "improved_answer": "改善された回答（必要な場合）",
    "confidence": 0.0-1.0
}}"""

        reflection_count = 0
        current_answer = initial_answer
        reflection_notes = []
        confidence = initial_confidence
        
        for i in range(min(self.settings.llm.max_retries, 3)):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "あなたは回答品質を評価・改善する専門家です。"},
                        {"role": "user", "content": reflection_prompt}
                    ],
                    temperature=0.1,  # Lower temperature for more consistent evaluation
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"}
                )
                
                reflection_result = json.loads(response.choices[0].message.content)
                reflection_count += 1
                
                if reflection_result.get("needs_improvement", False):
                    reflection_notes.append(reflection_result.get("improvement_notes", ""))
                    if "improved_answer" in reflection_result:
                        current_answer = reflection_result["improved_answer"]
                        confidence = reflection_result.get("confidence", confidence)
                else:
                    # No further improvement needed
                    confidence = reflection_result.get("confidence", confidence)
                    break
                    
            except Exception as e:
                logger.error(f"Reflection failed: {e}")
                break
        
        reflection_notes_str = " | ".join(reflection_notes) if reflection_notes else None
        
        return current_answer, reflection_notes_str, reflection_count, confidence
    
    def _create_citations(self, search_results: List[SearchResult]) -> List[Dict[str, Any]]:
        """Create citations from search results"""
        citations = []
        
        for result in search_results[:3]:  # Maximum 3 citations
            if result.source_type == 'manual':
                citation = {
                    'type': 'manual',
                    'title': result.title or 'Untitled',
                    'section': result.metadata.get('section'),
                    'page': result.metadata.get('page'),
                    'source_path': result.metadata.get('source_path'),
                    'updated_at': result.metadata.get('updated_at')
                }
            else:  # qa
                citation = {
                    'type': 'qa',
                    'question': result.metadata.get('question'),
                    'category': result.metadata.get('category'),
                    'tags': result.metadata.get('tags', []),
                    'source_system': result.metadata.get('source_system'),
                    'updated_at': result.metadata.get('updated_at')
                }
            
            citations.append(citation)
        
        return citations
    
    def format_answer_with_citations(self, generated_answer: GeneratedAnswer) -> str:
        """Format answer with citations for display"""
        formatted = f"{generated_answer.answer_text}\n\n"
        
        if generated_answer.citations:
            formatted += "【参考資料】\n"
            for i, citation in enumerate(generated_answer.citations, 1):
                if citation['type'] == 'manual':
                    ref = f"{i}. {citation['title']}"
                    if citation.get('section'):
                        ref += f" - {citation['section']}"
                    if citation.get('page'):
                        ref += f" (Page {citation['page']})"
                else:  # qa
                    ref = f"{i}. QA: {citation.get('category', 'General')}"
                    if citation.get('question'):
                        ref += f" - {citation['question'][:50]}..."
                
                formatted += ref + "\n"
        
        if generated_answer.confidence_score < 0.5:
            formatted += "\n⚠️ 注意: この回答の確信度が低いため、追加の確認をお勧めします。"
        
        return formatted

class PlanGenerator:
    """Generate lightweight plans for answering queries"""
    
    def __init__(self):
        self.settings = get_settings()
        self.client = AnswerGenerator()._initialize_client()
        self.model = self.settings.llm.chat_model
    
    def generate_plan(self, query: str) -> List[str]:
        """Generate a simple plan for answering the query"""
        
        prompt = f"""以下の質問に回答するための簡潔な計画を立ててください。

【質問】
{query}

【計画の要件】
- 3-5個の具体的なステップ
- 各ステップは1行で簡潔に
- 検索→確認→整形の流れを意識

計画をJSON配列形式で返してください:
["ステップ1", "ステップ2", "ステップ3"]"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "あなたは効率的な情報検索計画を立てる専門家です。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=500,
                response_format={"type": "json_object"}
            )
            
            # Parse response
            content = response.choices[0].message.content
            # Try to extract JSON array from the response
            import json
            if content.strip().startswith('['):
                plan_steps = json.loads(content)
            else:
                # If not direct array, try to find array in JSON object
                parsed = json.loads(content)
                plan_steps = parsed.get('steps', parsed.get('plan', []))
            
            return plan_steps if isinstance(plan_steps, list) else []
            
        except Exception as e:
            logger.error(f"Failed to generate plan: {e}")
            return [
                "キーワードを抽出して検索",
                "関連情報を収集",
                "回答を生成"
            ]

# Global generator instance
_answer_generator = None

def get_answer_generator() -> AnswerGenerator:
    """Get answer generator instance"""
    global _answer_generator
    if _answer_generator is None:
        settings = get_settings()
        
        # Use Vertex AI if provider is set to vertexai
        if settings.llm.provider == "vertexai" and VERTEX_AVAILABLE:
            _answer_generator = VertexAnswerGenerator()
        # Check for Gemini if Google API key is available
        elif os.getenv("GOOGLE_API_KEY") and GEMINI_AVAILABLE:
            _answer_generator = GeminiAnswerGenerator()
        elif settings.llm.provider == "vertexai" and GEMINI_AVAILABLE:
            # Use Gemini for Vertex AI as fallback
            _answer_generator = GeminiAnswerGenerator()
        else:
            _answer_generator = AnswerGenerator()
    return _answer_generator

def get_plan_generator():
    """Get plan generator instance"""
    settings = get_settings()
    
    # Use Vertex AI if provider is set to vertexai
    if settings.llm.provider == "vertexai" and VERTEX_AVAILABLE:
        return VertexPlanGenerator()
    # Check for Gemini if Google API key is available
    elif os.getenv("GOOGLE_API_KEY") and GEMINI_AVAILABLE:
        # GeminiAnswerGenerator includes plan generation
        return GeminiAnswerGenerator()
    else:
        return PlanGenerator()