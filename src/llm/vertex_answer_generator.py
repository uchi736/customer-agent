"""
Vertex AI Gemini-based answer generation with reflection
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import json
import os

import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, Part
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

class VertexAnswerGenerator:
    """Generate answers using Vertex AI Gemini"""
    
    def __init__(self):
        self.settings = get_settings()
        self.temperature = self.settings.llm.temperature
        self.max_tokens = self.settings.llm.max_tokens
        self._initialize_vertex()
        self.model_name = self.settings.llm.chat_model
        self.model = self._initialize_model()
    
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
        """Initialize Gemini model"""
        try:
            # Use Gemini 2.5 Flash if available, fallback to 1.5
            if "2.5" in self.model_name or self.model_name == "gemini-2.5-flash":
                model_name = "gemini-2.5-flash"
            else:
                model_name = self.model_name
                
            model = GenerativeModel(
                model_name=model_name,
                generation_config=GenerationConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                    top_p=0.95,
                    top_k=40,
                )
            )
            logger.info(f"Initialized Gemini model: {model_name}")
            return model
        except Exception as e:
            logger.error(f"Failed to initialize Gemini model: {e}")
            raise
    
    def generate_answer(self, 
                       query: str, 
                       search_results: List[SearchResult],
                       enable_reflection: Optional[bool] = None) -> GeneratedAnswer:
        """Generate answer based on query and search results"""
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
        """Generate initial answer using Gemini"""
        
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
            # Combine system and user prompts for Gemini
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            
            response = self.model.generate_content(
                full_prompt,
                generation_config=GenerationConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                )
            )
            
            answer = response.text
            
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
        result_factor = min(len(search_results) / 3, 1.0)
        
        # Check if answer seems complete
        answer_length_factor = min(len(answer) / 100, 1.0)
        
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

改善が必要な場合は、以下の形式で回答してください：

改善必要: はい/いいえ
改善点: （改善が必要な理由）
改善版回答: （改善された回答）
確信度: 0.0-1.0の数値"""

        reflection_count = 0
        current_answer = initial_answer
        reflection_notes = []
        confidence = initial_confidence
        
        for i in range(min(self.settings.llm.max_retries, 3)):
            try:
                response = self.model.generate_content(
                    reflection_prompt,
                    generation_config=GenerationConfig(
                        temperature=0.1,  # Lower temperature for evaluation
                        max_output_tokens=self.max_tokens,
                    )
                )
                
                reflection_text = response.text
                reflection_count += 1
                
                # Parse reflection response
                lines = reflection_text.split('\n')
                needs_improvement = False
                improved_answer = None
                
                for line in lines:
                    if '改善必要:' in line and 'はい' in line:
                        needs_improvement = True
                    elif '改善点:' in line:
                        note = line.replace('改善点:', '').strip()
                        if note:
                            reflection_notes.append(note)
                    elif '改善版回答:' in line:
                        # Get the improved answer (might be multiline)
                        idx = lines.index(line)
                        improved_parts = []
                        for next_line in lines[idx+1:]:
                            if '確信度:' not in next_line:
                                improved_parts.append(next_line)
                            else:
                                break
                        if improved_parts:
                            improved_answer = '\n'.join(improved_parts).strip()
                    elif '確信度:' in line:
                        try:
                            conf_str = line.replace('確信度:', '').strip()
                            confidence = float(conf_str)
                        except:
                            pass
                
                if needs_improvement and improved_answer:
                    current_answer = improved_answer
                else:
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
            formatted += "\n注意: この回答の確信度が低いため、追加の確認をお勧めします。"
        
        return formatted

class VertexPlanGenerator:
    """Generate lightweight plans using Vertex AI Gemini"""
    
    def __init__(self):
        self.settings = get_settings()
        self._initialize_vertex()
        self.model = GenerativeModel(
            model_name=self.settings.llm.chat_model,
            generation_config=GenerationConfig(
                temperature=0.3,
                max_output_tokens=500,
            )
        )
    
    def _initialize_vertex(self):
        """Initialize Vertex AI"""
        project_id = self.settings.llm.vertex_project_id
        location = self.settings.llm.vertex_location
        
        if self.settings.llm.vertex_credentials_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.settings.llm.vertex_credentials_path
        
        vertexai.init(project=project_id, location=location)
        
        # Check if model should be 2.5 Flash
        if "2.5" in self.settings.llm.chat_model or self.settings.llm.chat_model == "gemini-2.5-flash":
            self.model_name = "gemini-2.5-flash"
    
    def generate_plan(self, query: str) -> List[str]:
        """Generate a simple plan for answering the query"""
        
        prompt = f"""以下の質問に回答するための簡潔な計画を立ててください。

【質問】
{query}

【計画の要件】
- 3-5個の具体的なステップ
- 各ステップは1行で簡潔に
- 検索→確認→整形の流れを意識

計画を箇条書きで返してください。各行は「・」で始めてください。"""

        try:
            response = self.model.generate_content(prompt)
            
            # Parse response
            lines = response.text.split('\n')
            plan_steps = []
            for line in lines:
                line = line.strip()
                if line and (line.startswith('・') or line.startswith('-') or line.startswith('*')):
                    # Clean up the bullet point
                    step = line.lstrip('・-* ').strip()
                    if step:
                        plan_steps.append(step)
            
            return plan_steps if plan_steps else [
                "キーワードを抽出して検索",
                "関連情報を収集",
                "回答を生成"
            ]
            
        except Exception as e:
            logger.error(f"Failed to generate plan: {e}")
            return [
                "キーワードを抽出して検索",
                "関連情報を収集", 
                "回答を生成"
            ]