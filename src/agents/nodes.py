"""
Node implementations for RAG graph
"""
import logging
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI, ChatOpenAI, OpenAIEmbeddings

# Try to import optional providers
try:
    from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
    VERTEX_AVAILABLE = True
except ImportError:
    VERTEX_AVAILABLE = False
    ChatVertexAI = None
    VertexAIEmbeddings = None

try:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    ChatGoogleGenerativeAI = None
    GoogleGenerativeAIEmbeddings = None
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable

from src.state.rag_state import RAGState, GeneratedAnswer, Citation
from src.core.config import get_settings
from src.core.database import get_db_manager
from src.utils.text_processor import get_text_processor
from src.utils.error_handler import (
    with_retry, LLMError, EmbeddingError, SearchError,
    ErrorContext, RetryConfig
)

logger = logging.getLogger(__name__)

class RAGNodes:
    """Container for all RAG graph nodes"""
    
    def __init__(self):
        self.settings = get_settings()
        self.db = get_db_manager()
        # Initialize database connection pool
        try:
            self.db.initialize()
            logger.info("Database initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            # Continue without DB - some operations might still work
        self.text_processor = get_text_processor()
        self.llm = None
        self.embeddings = None
        self.unified_gen = None
        self.embed_gen = None
        self._init_llm()
        self._init_embeddings()
    
    def _init_llm(self):
        """Initialize LLM based on provider"""
        provider = self.settings.llm.provider
        
        if provider == "azure":
            self.llm = AzureChatOpenAI(
                azure_deployment=self.settings.llm.chat_model,
                azure_endpoint=self.settings.llm.azure_endpoint,
                api_key=self.settings.llm.azure_api_key,
                api_version=self.settings.llm.azure_api_version,
                temperature=self.settings.llm.temperature,
                max_tokens=self.settings.llm.max_tokens
            )
        elif provider == "openai":
            self.llm = ChatOpenAI(
                model=self.settings.llm.chat_model,
                api_key=self.settings.llm.api_key,
                temperature=self.settings.llm.temperature,
                max_tokens=self.settings.llm.max_tokens
            )
        elif provider == "vertexai":
            if VERTEX_AVAILABLE:
                # Initialize Vertex AI
                import vertexai
                vertexai.init(
                    project=self.settings.llm.vertex_project_id,
                    location=self.settings.llm.vertex_location
                )
                self.llm = ChatVertexAI(
                    model_name=self.settings.llm.chat_model,
                    temperature=self.settings.llm.temperature,
                    max_output_tokens=self.settings.llm.max_tokens
                )
            else:
                # Use fallback - try existing Vertex AI implementation
                try:
                    from src.llm.vertex_answer_generator import VertexAnswerGenerator
                    logger.info("Using Vertex AI answer generator fallback")
                    self.unified_gen = VertexAnswerGenerator()
                    self.llm = None
                except Exception as e:
                    logger.error(f"Failed to initialize Vertex AI: {e}")
                    raise ValueError(f"Vertex AI not available and fallback failed: {e}")
        elif provider == "gemini":
            if GEMINI_AVAILABLE:
                self.llm = ChatGoogleGenerativeAI(
                    model=self.settings.llm.chat_model,
                    google_api_key=self.settings.llm.gemini_api_key,
                    temperature=self.settings.llm.temperature,
                    max_output_tokens=self.settings.llm.max_tokens
                )
            else:
                # Use fallback
                from src.llm.unified_generator import UnifiedAnswerGenerator
                logger.info("LangChain Gemini not available, using unified generator")
                self.unified_gen = UnifiedAnswerGenerator()
                self.llm = None
        else:
            # Fallback to unified generator
            from src.llm.unified_generator import UnifiedAnswerGenerator
            logger.warning(f"Using fallback unified generator for provider: {provider}")
            self.unified_gen = UnifiedAnswerGenerator()
            self.llm = None  # Will use unified_gen instead
    
    def _init_embeddings(self):
        """Initialize embeddings based on provider"""
        provider = self.settings.llm.provider
        
        if provider == "azure":
            self.embeddings = AzureOpenAIEmbeddings(
                azure_deployment=self.settings.llm.azure_embed_deployment,
                azure_endpoint=self.settings.llm.azure_endpoint,
                api_key=self.settings.llm.azure_api_key,
                api_version=self.settings.llm.azure_api_version
            )
        elif provider == "openai":
            self.embeddings = OpenAIEmbeddings(
                model=self.settings.llm.embed_model,
                api_key=self.settings.llm.api_key
            )
        elif provider == "vertexai":
            if VERTEX_AVAILABLE:
                self.embeddings = VertexAIEmbeddings(
                    model_name=self.settings.llm.embed_model
                )
            else:
                # Use fallback - try existing Vertex AI embeddings
                try:
                    from src.llm.vertex_embeddings import VertexEmbeddings
                    logger.info("Using Vertex AI embeddings fallback")
                    self.embed_gen = VertexEmbeddings()
                    self.embeddings = None
                except Exception as e:
                    logger.error(f"Failed to initialize Vertex AI embeddings: {e}")
                    # Try generic fallback
                    from src.llm.embeddings import get_embedding_generator
                    self.embed_gen = get_embedding_generator()
                    self.embeddings = None
        elif provider == "gemini":
            if GEMINI_AVAILABLE:
                self.embeddings = GoogleGenerativeAIEmbeddings(
                    model=self.settings.llm.embed_model,
                    google_api_key=self.settings.llm.gemini_api_key
                )
            else:
                # Use fallback
                from src.llm.embeddings import get_embedding_generator
                logger.info("LangChain Gemini embeddings not available, using fallback")
                self.embed_gen = get_embedding_generator()
                self.embeddings = None
        else:
            # Fallback to existing embedding generator
            from src.llm.embeddings import get_embedding_generator
            logger.warning(f"Using fallback embedding generator for provider: {provider}")
            self.embed_gen = get_embedding_generator()
            self.embeddings = None  # Will use embed_gen instead
    
    @traceable(name="plan_search")
    @with_retry(exceptions=(LLMError, Exception), config=RetryConfig(max_attempts=3))
    def plan_search(self, state: RAGState) -> Dict[str, Any]:
        """Plan search strategy with error handling"""
        query = state["query"]
        
        try:
            # Create planning prompt
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a search planning assistant. Analyze the user's question and create a search plan."),
                ("user", """Question: {query}
                
                Create a search plan with:
                1. Key search terms (Japanese and English if applicable)
                2. Search strategy (hybrid/fts/vector)
                3. 3-5 step plan
                
                Format:
                KEYWORDS: [list keywords]
                STRATEGY: [hybrid/fts/vector]
                STEPS:
                1. [step 1]
                2. [step 2]
                ...""")
            ])
            
            if self.llm:
                chain = prompt | self.llm | StrOutputParser()
                result = chain.invoke({"query": query})
            else:
                # Use unified generator fallback
                prompt_text = prompt.format_messages(query=query)[1].content
                result = self.unified_gen._call_llm(prompt_text)
            
            # Parse result
            lines = result.split('\n')
            keywords = []
            strategy = "hybrid"
            steps = []
            
            for line in lines:
                if line.startswith("KEYWORDS:"):
                    keywords = [k.strip() for k in line.replace("KEYWORDS:", "").split(",")]
                elif line.startswith("STRATEGY:"):
                    strategy = line.replace("STRATEGY:", "").strip().lower()
                elif line.strip() and line[0].isdigit():
                    steps.append(line.strip())
            
            return {
                "search_plan": steps,
                "search_strategy": strategy
            }
        except Exception as e:
            logger.error(f"Error in plan_search: {e}")
            raise LLMError(f"Failed to plan search: {e}") from e
    
    @traceable(name="search_fts")
    def search_fts(self, state: RAGState) -> Dict[str, Any]:
        """Full-text search node with database routing support"""
        query = state["query"]
        route = state.get("database_route", "parallel")
        keywords = state.get("search_keywords", [])
        
        # Skip if this database is not selected
        if route == "qa_only":
            logger.info("Skipping FTS search (qa_only route)")
            return {"fts_results": []}
        
        # Generate search tokens
        tokens = self.text_processor.generate_search_tokens(query)
        
        # Add routing keywords if available
        if keywords:
            tokens += " " + " ".join(keywords)
        
        # Search in database
        results = self.db.search_manual_fts(tokens, limit=10)
        
        # Convert to Documents
        documents = []
        for r in results:
            doc = Document(
                page_content=r.get("content", ""),
                metadata={
                    "doc_id": r.get("doc_id"),
                    "title": r.get("title"),
                    "source_type": "manual",
                    "score": r.get("score", 0.0),
                    "database": "manual_docs"
                }
            )
            documents.append(doc)
        
        logger.info(f"FTS search found {len(documents)} results from manual_docs")
        return {"fts_results": documents}
    
    @traceable(name="search_vector")
    def search_vector(self, state: RAGState) -> Dict[str, Any]:
        """Vector search node with database routing support"""
        query = state["query"]
        route = state.get("database_route", "parallel")
        
        # Skip if this database is not selected
        if route == "manual_only":
            logger.info("Skipping vector search (manual_only route)")
            return {"vector_results": []}
        
        # Generate embedding
        if self.embeddings:
            embedding = self.embeddings.embed_query(query)
        else:
            # Use fallback embedding generator
            embedding = self.embed_gen.generate_embedding(query)
        
        # Search in database
        results = self.db.search_qa_vector(embedding, limit=10)
        
        # Convert to Documents
        documents = []
        for r in results:
            doc = Document(
                page_content=f"Q: {r.get('question', '')}\nA: {r.get('answer', '')}",
                metadata={
                    "qa_id": r.get("qa_id"),
                    "category": r.get("category"),
                    "source_type": "qa",
                    "score": r.get("score", 0.0),
                    "database": "qa_pairs"
                }
            )
            documents.append(doc)
        
        logger.info(f"Vector search found {len(documents)} results from qa_pairs")
        return {"vector_results": documents}
    
    @traceable(name="rrf_fusion")
    def rrf_fusion(self, state: RAGState) -> Dict[str, Any]:
        """RRF fusion node with routing priority support"""
        fts_results = state.get("fts_results", [])
        vector_results = state.get("vector_results", [])
        route = state.get("database_route", "parallel")
        k = self.settings.rag.rrf_k
        
        # Determine weights based on routing
        weight_config = {
            "manual_first": {"fts": 0.7, "vector": 0.3},
            "qa_first": {"fts": 0.3, "vector": 0.7},
            "parallel": {"fts": 0.5, "vector": 0.5},
            "manual_only": {"fts": 1.0, "vector": 0.0},
            "qa_only": {"fts": 0.0, "vector": 1.0}
        }
        weights = weight_config.get(route, {"fts": 0.5, "vector": 0.5})
        
        # Create document scores with weighted RRF
        doc_scores = {}
        
        # Process FTS results with weight
        for rank, doc in enumerate(fts_results):
            doc_id = doc.metadata.get("doc_id") or doc.metadata.get("qa_id")
            if doc_id:
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        "doc": doc,
                        "score": 0.0
                    }
                # Apply weight to FTS results
                doc_scores[doc_id]["score"] += weights["fts"] * (1.0 / (k + rank + 1))
        
        # Process vector results with weight
        for rank, doc in enumerate(vector_results):
            doc_id = doc.metadata.get("doc_id") or doc.metadata.get("qa_id")
            if doc_id:
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        "doc": doc,
                        "score": 0.0
                    }
                # Apply weight to vector results
                doc_scores[doc_id]["score"] += weights["vector"] * (1.0 / (k + rank + 1))
        
        # Sort by RRF score
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)
        
        # Get top K results
        top_k = self.settings.rag.top_k
        final_results = [item["doc"] for item in sorted_docs[:top_k]]
        
        return {"rrf_results": final_results}
    
    @traceable(name="generate_answer")
    def generate_answer(self, state: RAGState) -> Dict[str, Any]:
        """Answer generation node"""
        query = state["query"]
        search_results = state.get("rrf_results", [])
        
        if not search_results:
            return {
                "generated_answer": GeneratedAnswer(
                    answer_text="申し訳ございません。関連する情報が見つかりませんでした。",
                    citations=[],
                    confidence_score=0.0
                )
            }
        
        # Build context
        context_parts = []
        citations = []
        
        for i, doc in enumerate(search_results):
            content = doc.page_content
            context_parts.append(f"[Source {i+1}]\n{content}")
            
            # Create citation
            citation = Citation(
                source_id=doc.metadata.get("doc_id") or doc.metadata.get("qa_id"),
                source_type=doc.metadata.get("source_type"),
                title=doc.metadata.get("title", f"Source {i+1}"),
                content_snippet=content[:200] + "..." if len(content) > 200 else content,
                relevance_score=doc.metadata.get("score", 0.0)
            )
            citations.append(citation)
        
        context = "\n\n".join(context_parts)
        
        # Create answer prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant answering questions based on provided context.
            Answer in Japanese. Be concise and accurate.
            If the context doesn't contain relevant information, say so."""),
            ("user", """Context:
            {context}
            
            Question: {query}
            
            Answer:""")
        ])
        
        if self.llm:
            chain = prompt | self.llm | StrOutputParser()
            answer_text = chain.invoke({"context": context, "query": query})
        else:
            # Use unified generator fallback
            prompt_text = prompt.format_messages(context=context, query=query)[1].content
            answer_text = self.unified_gen._call_llm(prompt_text)
        
        # Calculate confidence score
        confidence_score = min(0.9, sum(doc.metadata.get("score", 0.5) for doc in search_results) / len(search_results))
        
        generated_answer = GeneratedAnswer(
            answer_text=answer_text,
            citations=citations,
            confidence_score=confidence_score
        )
        
        return {"generated_answer": generated_answer}
    
    @traceable(name="check_reflection")
    def check_reflection(self, state: RAGState) -> Dict[str, Any]:
        """Check if reflection is needed"""
        # Check if reflection is enabled (default: True as per CLAUDE.md)
        enable_reflection = getattr(self.settings.rag, 'enable_reflection', True)
        if not enable_reflection:
            return {"should_reflect": False}
            
        answer = state.get("generated_answer")
        reflection_count = state.get("reflection_count", 0)
        
        should_reflect = False
        
        if answer and reflection_count < 3:
            # Check confidence score
            if answer.confidence_score < 0.7:
                should_reflect = True
            # Check if no citations
            elif len(answer.citations) == 0:
                should_reflect = True
        
        return {"should_reflect": should_reflect}
    
    @traceable(name="reflect_and_improve")
    def reflect_and_improve(self, state: RAGState) -> Dict[str, Any]:
        """Reflection node to improve answer"""
        answer = state.get("generated_answer")
        query = state["query"]
        reflection_count = state.get("reflection_count", 0)
        reflection_notes = state.get("reflection_notes", [])
        
        # Create reflection prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a quality checker. Analyze the answer and suggest improvements."),
            ("user", """Question: {query}
            Answer: {answer}
            Confidence: {confidence}
            
            Identify issues and suggest improvements:
            1. Is the answer complete?
            2. Are citations appropriate?
            3. What additional information is needed?
            
            Provide specific improvement suggestions.""")
        ])
        
        if self.llm:
            chain = prompt | self.llm | StrOutputParser()
            reflection = chain.invoke({
                "query": query,
                "answer": answer.answer_text if answer else "",
                "confidence": answer.confidence_score if answer else 0
            })
        else:
            # Use unified generator fallback
            prompt_text = prompt.format_messages(
                query=query,
                answer=answer.answer_text if answer else "",
                confidence=answer.confidence_score if answer else 0
            )[1].content
            reflection = self.unified_gen._call_llm(prompt_text)
        
        # Update state
        reflection_notes.append(reflection)
        
        return {
            "reflection_count": reflection_count + 1,
            "reflection_notes": reflection_notes
            # Don't update search_strategy here to avoid concurrent update error
        }
    
    @traceable(name="database_router")
    def route_database(self, state: RAGState) -> Dict[str, Any]:
        """質問を分析してデータベースと検索戦略をルーティング"""
        query = state["query"]
        
        # プロンプトマネージャーを使用（存在しない場合は作成）
        if not hasattr(self, 'prompts'):
            from src.prompts.helpdesk_prompts import HelpDeskAgentPrompts
            self.prompts = HelpDeskAgentPrompts()
        
        # LLMベースのルーティング判定
        messages = self.prompts.get_database_router_messages(query)
        prompt = ChatPromptTemplate.from_messages(messages)
        
        try:
            if self.llm:
                chain = prompt | self.llm | StrOutputParser()
                result = chain.invoke({"question": query})
            else:
                # フォールバック処理
                result = self._fallback_routing(query)
            
            # 結果をパース
            route_info = self._parse_routing_result(result)
            
            # ヒューリスティックによる補正
            route_info = self._apply_routing_heuristics(query, route_info)
            
            return {
                "database_route": route_info["route"],
                "route_reason": route_info["reason"],
                "search_keywords": route_info["keywords"],
                "route_confidence": route_info["confidence"],
                "search_strategy": self._determine_search_strategy(route_info)
            }
        except Exception as e:
            logger.error(f"Error in database routing: {e}")
            # エラー時はデフォルトで両方検索
            return {
                "database_route": "parallel",
                "route_reason": "Error in routing, using default",
                "search_keywords": [],
                "route_confidence": "低",
                "search_strategy": "hybrid"
            }
    
    def _parse_routing_result(self, result: str) -> Dict[str, Any]:
        """ルーティング結果をパース"""
        lines = result.split('\n')
        route_info = {
            "route": "parallel",  # デフォルト
            "reason": "",
            "keywords": [],
            "confidence": "中"
        }
        
        for line in lines:
            if line.startswith("ROUTE:"):
                route_info["route"] = line.replace("ROUTE:", "").strip()
            elif line.startswith("REASON:"):
                route_info["reason"] = line.replace("REASON:", "").strip()
            elif line.startswith("KEYWORDS:"):
                keywords = line.replace("KEYWORDS:", "").strip()
                route_info["keywords"] = [k.strip() for k in keywords.split(",") if k.strip()]
            elif line.startswith("CONFIDENCE:"):
                route_info["confidence"] = line.replace("CONFIDENCE:", "").strip()
        
        return route_info
    
    def _apply_routing_heuristics(self, query: str, route_info: Dict) -> Dict:
        """ヒューリスティックによるルーティング補正"""
        query_lower = query.lower()
        
        # 強制的にQA優先にすべきパターン
        qa_priority_patterns = [
            "パスワード", "ログイン", "エラー", "できない", 
            "失敗", "動かない", "表示されない", "忘れ"
        ]
        
        # 強制的にマニュアル優先にすべきパターン
        manual_priority_patterns = [
            "手順", "設定", "インストール", "構成", 
            "仕様", "機能", "一覧", "詳細", "方法"
        ]
        
        # パターンマッチングで補正
        for pattern in qa_priority_patterns:
            if pattern in query_lower:
                if route_info["route"] == "manual_only":
                    route_info["route"] = "qa_first"
                    route_info["reason"] += f" (補正: '{pattern}'を検出)"
                break
        
        for pattern in manual_priority_patterns:
            if pattern in query_lower:
                if route_info["route"] == "qa_only":
                    route_info["route"] = "manual_first"
                    route_info["reason"] += f" (補正: '{pattern}'を検出)"
                break
        
        return route_info
    
    def _determine_search_strategy(self, route_info: Dict) -> str:
        """ルーティング結果から検索戦略を決定"""
        route = route_info["route"]
        
        # データベース選択に基づく検索戦略
        strategy_map = {
            "manual_only": "fts",      # マニュアルはFTS検索
            "qa_only": "vector",        # QAはベクトル検索
            "manual_first": "hybrid_manual_priority",
            "qa_first": "hybrid_qa_priority",
            "parallel": "hybrid"
        }
        
        return strategy_map.get(route, "hybrid")
    
    def _fallback_routing(self, query: str) -> str:
        """LLMが使用できない場合のフォールバックルーティング"""
        query_lower = query.lower()
        
        # キーワードベースの簡易判定
        if any(word in query_lower for word in ["エラー", "できない", "パスワード", "ログイン"]):
            return "ROUTE: qa_first\nREASON: Error or login related query\nKEYWORDS: \nCONFIDENCE: 中"
        elif any(word in query_lower for word in ["手順", "設定", "方法", "インストール"]):
            return "ROUTE: manual_first\nREASON: Procedure or setup related query\nKEYWORDS: \nCONFIDENCE: 中"
        else:
            return "ROUTE: parallel\nREASON: General query\nKEYWORDS: \nCONFIDENCE: 低"