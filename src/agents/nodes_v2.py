"""
RAG Nodes with XYZ System Helpdesk Prompts
Enhanced version using the provided prompt templates
"""
import logging
from typing import Dict, Any, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable

from src.core.config import get_settings
from src.core.database import get_db_manager
from src.state.rag_state import RAGState, GeneratedAnswer, Citation
from src.utils.text_processor import TextProcessor
from src.utils.error_handler import with_retry, RetryConfig, LLMError
from src.prompts.helpdesk_prompts import HelpDeskAgentPrompts

logger = logging.getLogger(__name__)


class RAGNodesV2:
    """Enhanced RAG nodes with XYZ System Helpdesk prompts"""
    
    def __init__(self):
        self.settings = get_settings()
        self.db = get_db_manager()
        self.text_processor = TextProcessor()
        self.prompts = HelpDeskAgentPrompts()
        
        # Initialize database connection
        try:
            self.db.initialize()
            logger.info("Database initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
        
        # Initialize LLM
        self._init_llm()
    
    def _init_llm(self):
        """Initialize LLM based on provider"""
        provider = self.settings.llm.provider
        
        if provider == "azure":
            from langchain_openai import AzureChatOpenAI
            self.llm = AzureChatOpenAI(
                deployment_name=self.settings.llm.chat_model,
                temperature=self.settings.llm.temperature,
                max_tokens=self.settings.llm.max_tokens,
                api_version=self.settings.llm.azure_api_version
            )
        elif provider == "openai":
            from langchain_openai import ChatOpenAI
            self.llm = ChatOpenAI(
                model=self.settings.llm.chat_model,
                temperature=self.settings.llm.temperature,
                max_tokens=self.settings.llm.max_tokens
            )
        else:
            # Fallback to unified generator
            from src.llm.unified_generator import UnifiedAnswerGenerator
            self.unified_gen = UnifiedAnswerGenerator()
            self.llm = None
    
    @traceable(name="plan_search_v2")
    @with_retry(exceptions=(LLMError, Exception), config=RetryConfig(max_attempts=3))
    def plan_search(self, state: RAGState) -> Dict[str, Any]:
        """Plan search strategy using XYZ System prompts"""
        query = state["query"]
        
        try:
            # Get planner messages from prompt manager
            messages = self.prompts.get_planner_messages(query)
            prompt = ChatPromptTemplate.from_messages(messages)
            
            if self.llm:
                chain = prompt | self.llm | StrOutputParser()
                result = chain.invoke({"question": query})
            else:
                # Fallback
                prompt_text = prompt.format_messages(question=query)[1].content
                result = self.unified_gen._call_llm(prompt_text)
            
            # Parse subtasks from result
            subtasks = self._parse_subtasks(result)
            
            # Determine search strategy based on subtasks
            strategy = self._determine_strategy(subtasks)
            
            return {
                "search_plan": subtasks,
                "search_strategy": strategy,
                "subtasks": subtasks
            }
        except Exception as e:
            logger.error(f"Error in plan_search_v2: {e}")
            raise LLMError(f"Failed to plan search: {e}") from e
    
    def _parse_subtasks(self, result: str) -> List[str]:
        """Parse subtasks from planner result"""
        subtasks = []
        lines = result.split('\n')
        
        for line in lines:
            line = line.strip()
            # Look for bullet points or numbered items
            if line and (
                line.startswith('-') or 
                line.startswith('*') or 
                line.startswith('・') or
                (line[0].isdigit() and '.' in line[:3])
            ):
                # Clean up the line
                cleaned = line.lstrip('-*・0123456789. ')
                if cleaned:
                    subtasks.append(cleaned)
        
        # If no subtasks found, create default ones
        if not subtasks:
            subtasks = ["検索対象の情報を調査", "関連情報を収集", "回答を生成"]
        
        return subtasks
    
    def _determine_strategy(self, subtasks: List[str]) -> str:
        """Determine search strategy based on subtasks"""
        # Default to hybrid for comprehensive search
        return "hybrid"
    
    @traceable(name="execute_subtask")
    def execute_subtask(self, state: RAGState) -> Dict[str, Any]:
        """Execute a single subtask"""
        subtasks = state.get("subtasks", [])
        current_subtask_idx = state.get("current_subtask_idx", 0)
        
        if current_subtask_idx >= len(subtasks):
            return {"subtask_complete": True}
        
        subtask = subtasks[current_subtask_idx]
        
        # Get subtask execution messages
        messages = self.prompts.get_subtask_messages(subtask)
        prompt = ChatPromptTemplate.from_messages(messages)
        
        if self.llm:
            chain = prompt | self.llm | StrOutputParser()
            tool_selection = chain.invoke({"subtask": subtask})
        else:
            prompt_text = prompt.format_messages(subtask=subtask)[1].content
            tool_selection = self.unified_gen._call_llm(prompt_text)
        
        # Execute the selected tool
        tool_result = self._execute_tool(tool_selection, state["query"])
        
        # Store result
        subtask_results = state.get("subtask_results", [])
        subtask_results.append({
            "subtask": subtask,
            "result": tool_result,
            "attempt": 1
        })
        
        return {
            "current_subtask_idx": current_subtask_idx + 1,
            "subtask_results": subtask_results,
            "last_subtask_result": tool_result
        }
    
    def _execute_tool(self, tool_selection: str, query: str) -> str:
        """Execute the selected search tool"""
        # Determine which tool to use from the selection
        if "vector" in tool_selection.lower():
            return self._search_vector(query)
        elif "fts" in tool_selection.lower() or "full" in tool_selection.lower():
            return self._search_fts(query)
        else:
            # Default to hybrid
            return self._search_hybrid(query)
    
    def _search_fts(self, query: str) -> str:
        """Execute full-text search"""
        tokens = self.text_processor.generate_search_tokens(query)
        results = self.db.search_manual_fts(tokens, limit=5)
        
        if not results:
            return "全文検索で結果が見つかりませんでした。"
        
        result_text = "全文検索結果:\n"
        for i, r in enumerate(results[:3], 1):
            result_text += f"{i}. {r.get('title', 'No title')}: {r.get('content', '')[:200]}...\n"
        
        return result_text
    
    def _search_vector(self, query: str) -> str:
        """Execute vector search"""
        # Generate embedding
        from src.llm.embeddings import get_embedding_generator
        embed_gen = get_embedding_generator()
        embedding = embed_gen.generate_embedding(query)
        
        # Search
        results = self.db.search_qa_vector(embedding, limit=5)
        
        if not results:
            return "ベクトル検索で結果が見つかりませんでした。"
        
        result_text = "ベクトル検索結果:\n"
        for i, r in enumerate(results[:3], 1):
            result_text += f"{i}. Q: {r.get('question', '')[:100]}...\n   A: {r.get('answer', '')[:200]}...\n"
        
        return result_text
    
    def _search_hybrid(self, query: str) -> str:
        """Execute hybrid search"""
        fts_result = self._search_fts(query)
        vector_result = self._search_vector(query)
        
        return f"ハイブリッド検索結果:\n\n{fts_result}\n\n{vector_result}"
    
    @traceable(name="reflect_subtask")
    def reflect_subtask(self, state: RAGState) -> Dict[str, Any]:
        """Reflect on subtask execution results"""
        subtask_results = state.get("subtask_results", [])
        if not subtask_results:
            return {"should_retry": False}
        
        last_result = subtask_results[-1]
        subtask = last_result["subtask"]
        result = last_result["result"]
        attempt = last_result["attempt"]
        
        # Get reflection messages
        messages = self.prompts.get_reflection_messages(subtask, result, attempt)
        prompt = ChatPromptTemplate.from_messages(messages)
        
        if self.llm:
            chain = prompt | self.llm | StrOutputParser()
            reflection = chain.invoke({
                "subtask": subtask,
                "result": result,
                "attempt": attempt
            })
        else:
            prompt_text = prompt.format_messages(
                subtask=subtask,
                result=result,
                attempt=attempt
            )[1].content
            reflection = self.unified_gen._call_llm(prompt_text)
        
        # Determine if retry is needed
        should_retry = attempt < 3 and "不十分" in reflection
        
        if should_retry:
            # Update attempt count
            subtask_results[-1]["attempt"] = attempt + 1
            subtask_results[-1]["advice"] = reflection
        
        return {
            "should_retry": should_retry,
            "reflection": reflection,
            "subtask_results": subtask_results
        }
    
    @traceable(name="generate_final_answer")
    def generate_final_answer(self, state: RAGState) -> Dict[str, Any]:
        """Generate final answer using all subtask results"""
        query = state["query"]
        subtask_results = state.get("subtask_results", [])
        
        # Format subtask results
        results_text = ""
        for sr in subtask_results:
            results_text += f"\n【{sr['subtask']}】\n{sr['result']}\n"
        
        # Get final answer messages
        messages = self.prompts.get_final_answer_messages(query, results_text)
        prompt = ChatPromptTemplate.from_messages(messages)
        
        if self.llm:
            chain = prompt | self.llm | StrOutputParser()
            answer_text = chain.invoke({
                "question": query,
                "subtask_results": results_text
            })
        else:
            prompt_text = prompt.format_messages(
                question=query,
                subtask_results=results_text
            )[1].content
            answer_text = self.unified_gen._call_llm(prompt_text)
        
        # Create citations from subtask results
        citations = []
        for i, sr in enumerate(subtask_results, 1):
            if "検索結果" in sr.get("result", ""):
                citation = Citation(
                    source_id=f"subtask_{i}",
                    source_type="search",
                    title=sr["subtask"],
                    content_snippet=sr["result"][:200] + "...",
                    relevance_score=0.8
                )
                citations.append(citation)
        
        # Calculate confidence based on results
        confidence_score = min(0.9, 0.5 + len(citations) * 0.1)
        
        generated_answer = GeneratedAnswer(
            answer_text=answer_text,
            citations=citations,
            confidence_score=confidence_score
        )
        
        return {"generated_answer": generated_answer}
    
    @traceable(name="check_completion")
    def check_completion(self, state: RAGState) -> Dict[str, Any]:
        """Check if all subtasks are complete"""
        subtasks = state.get("subtasks", [])
        current_idx = state.get("current_subtask_idx", 0)
        
        all_complete = current_idx >= len(subtasks)
        
        return {"all_subtasks_complete": all_complete}