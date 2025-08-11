"""
Main RAG graph implementation using LangGraph
"""
import logging
import uuid
from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langsmith import traceable

from src.state.rag_state import RAGState
from src.agents.nodes import RAGNodes

logger = logging.getLogger(__name__)

def should_continue_reflection(state: RAGState) -> Literal["reflect", "end"]:
    """Determine if reflection should continue"""
    if state.get("should_reflect", False) and state.get("reflection_count", 0) < 3:
        return "reflect"
    return "end"

def determine_search_strategy(state: RAGState) -> Literal["fts", "vector", "both"]:
    """Determine which search path to take, considering database routing"""
    strategy = state.get("search_strategy", "hybrid")
    
    # Map routing-aware strategies to search paths
    if strategy in ["fts", "manual_only"]:
        return "fts"
    elif strategy in ["vector", "qa_only"]:
        return "vector"
    elif strategy in ["hybrid", "hybrid_manual_priority", "hybrid_qa_priority", "parallel"]:
        return "both"
    else:
        return "both"

@traceable(name="create_rag_graph")
def create_rag_graph(checkpointer=None):
    """
    Create the RAG graph with all nodes and edges
    
    Args:
        checkpointer: Optional checkpointer for persistence
    
    Returns:
        Compiled StateGraph
    """
    # Initialize nodes
    nodes = RAGNodes()
    
    # Create graph
    graph = StateGraph(RAGState)
    
    # Add nodes
    graph.add_node("database_router", nodes.route_database)  # New router node
    graph.add_node("planner", nodes.plan_search)
    graph.add_node("fts_search", nodes.search_fts)
    graph.add_node("vector_search", nodes.search_vector)
    graph.add_node("rrf_fusion", nodes.rrf_fusion)
    graph.add_node("generate_answer", nodes.generate_answer)
    graph.add_node("check_reflection", nodes.check_reflection)
    graph.add_node("reflect", nodes.reflect_and_improve)
    
    # Set entry point to router
    graph.set_entry_point("database_router")
    
    # Add edge from router to planner
    graph.add_edge("database_router", "planner")
    
    # Add edges from planner
    graph.add_conditional_edges(
        "planner",
        determine_search_strategy,
        {
            "fts": "fts_search",
            "vector": "vector_search",
            "both": "fts_search"
        }
    )
    
    # Add parallel search edges
    graph.add_edge("fts_search", "rrf_fusion")
    graph.add_edge("vector_search", "rrf_fusion")
    
    # If both searches are needed, connect them
    graph.add_conditional_edges(
        "fts_search",
        lambda state: "vector" if state.get("search_strategy") == "hybrid" else "fusion",
        {
            "vector": "vector_search",
            "fusion": "rrf_fusion"
        }
    )
    
    # Add edges for answer generation
    graph.add_edge("rrf_fusion", "generate_answer")
    graph.add_edge("generate_answer", "check_reflection")
    
    # Add conditional edge for reflection
    graph.add_conditional_edges(
        "check_reflection",
        should_continue_reflection,
        {
            "reflect": "reflect",
            "end": END
        }
    )
    
    # Reflection loops back to planner
    graph.add_edge("reflect", "planner")
    
    # Compile graph
    if checkpointer:
        return graph.compile(checkpointer=checkpointer)
    else:
        return graph.compile()

class RAGGraphExecutor:
    """Executor for RAG graph with LangSmith integration"""
    
    def __init__(self, use_memory=False):
        """
        Initialize RAG graph executor
        
        Args:
            use_memory: Whether to use memory/checkpointing
        """
        self.checkpointer = MemorySaver() if use_memory else None
        self.graph = create_rag_graph(self.checkpointer)
    
    @traceable(name="execute_rag_query")
    def execute(self, query: str, session_id: str = None, config: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Execute RAG query
        
        Args:
            query: User question
            session_id: Optional session ID for continuity
            config: Optional LangSmith config (tags, run_name, etc.)
        
        Returns:
            Execution result with answer and metadata
        """
        # Initialize state
        if not session_id:
            session_id = str(uuid.uuid4())
            
        initial_state = {
            "query": query,
            "session_id": session_id,
            "search_plan": [],
            "search_strategy": "hybrid",
            "fts_results": [],
            "vector_results": [],
            "rrf_results": [],
            "generated_answer": None,
            "reflection_count": 0,
            "should_reflect": False,
            "reflection_notes": [],
            "processing_time_ms": 0,
            "error": None
        }
        
        # Default config
        if config is None:
            config = {
                "tags": ["rag", "production"],
                "run_name": f"rag_query_{session_id}",
                "metadata": {
                    "query": query[:100],
                    "session_id": session_id
                }
            }
        
        # Add configurable for checkpointer if memory is enabled
        if self.checkpointer:
            config["configurable"] = {
                "thread_id": session_id,
                "checkpoint_ns": "rag_conversation"
            }
        
        try:
            # Execute graph
            import time
            start_time = time.time()
            
            result = self.graph.invoke(initial_state, config)
            
            # Calculate processing time
            result["processing_time_ms"] = int((time.time() - start_time) * 1000)
            
            return result
            
        except Exception as e:
            logger.error(f"Error executing RAG graph: {e}")
            return {
                **initial_state,
                "error": str(e)
            }
    
    def stream(self, query: str, session_id: str = None, config: Dict[str, Any] = None):
        """
        Stream RAG execution for real-time updates
        
        Args:
            query: User question
            session_id: Optional session ID
            config: Optional LangSmith config
        
        Yields:
            Intermediate states during execution
        """
        if not session_id:
            session_id = str(uuid.uuid4())
            
        initial_state = {
            "query": query,
            "session_id": session_id,
            "search_plan": [],
            "search_strategy": "hybrid",
            "fts_results": [],
            "vector_results": [],
            "rrf_results": [],
            "generated_answer": None,
            "reflection_count": 0,
            "should_reflect": False,
            "reflection_notes": [],
            "processing_time_ms": 0,
            "error": None
        }
        
        if config is None:
            config = {
                "tags": ["rag", "streaming"],
                "run_name": f"rag_stream_{session_id}"
            }
        
        # Add configurable for checkpointer if memory is enabled
        if self.checkpointer:
            config["configurable"] = {
                "thread_id": session_id,
                "checkpoint_ns": "rag_conversation"
            }
        
        try:
            for state in self.graph.stream(initial_state, config):
                yield state
        except Exception as e:
            logger.error(f"Error streaming RAG graph: {e}")
            yield {"error": str(e)}

# Convenience function for quick execution
@traceable(name="execute_rag_query")
def execute_rag_query(query: str, use_memory: bool = False) -> Dict[str, Any]:
    """
    Convenience function to execute RAG query
    
    Args:
        query: User question
        use_memory: Whether to use memory/checkpointing
    
    Returns:
        Query result
    """
    executor = RAGGraphExecutor(use_memory=use_memory)
    return executor.execute(query)