#!/usr/bin/env python
"""
XYZ System Helpdesk Agent - LangGraph Version
"""
from dotenv import load_dotenv
load_dotenv(override=False)

import os
import sys
import click
import logging
import uuid
from pathlib import Path
from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn

# Set UTF-8 encoding for Windows
if sys.platform == "win32":
    import subprocess
    subprocess.run("chcp 65001", shell=True, capture_output=True)

# LangSmith setup
os.environ.setdefault("LANGSMITH_TRACING", "true")

from src.agents.rag_graph import RAGGraphExecutor
from src.state.rag_state import GeneratedAnswer
from src.core.config import get_settings
from src.core.database import get_db_manager
from src.ingestion.ingestor import create_ingestor

# Initialize Rich console
console = Console()

# Configure logging - suppress httpx logs
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress verbose logs (only show warnings and errors)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("langchain_core").setLevel(logging.WARNING)
logging.getLogger("langsmith").setLevel(logging.WARNING)
logging.getLogger("src.core.database").setLevel(logging.WARNING)
logging.getLogger("src.agents.nodes").setLevel(logging.WARNING)

@click.group()
@click.option('--debug', is_flag=True, help='Enable debug mode')
def cli(debug):
    """XYZ System Helpdesk Agent CLI - LangGraph Version"""
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Check LangSmith configuration
    if os.getenv("LANGSMITH_API_KEY"):
        console.print("[green]OK: LangSmith tracing enabled[/green]")
    else:
        console.print("[yellow]WARNING: LangSmith API key not set - tracing disabled[/yellow]")

@cli.command()
@click.option('--query', '-q', prompt='Enter your question', help='Question to ask')
@click.option('--session-id', '-s', help='Session ID for conversation continuity')
@click.option('--memory', is_flag=True, help='Enable conversation memory')
@click.option('--stream', is_flag=True, help='Stream execution results')
@click.option('--tags', multiple=True, help='Tags for LangSmith tracing')
def ask(query, session_id, memory, stream, tags):
    """Ask a question and get an answer using LangGraph"""
    
    # Generate session ID if not provided
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # LangSmith configuration
    config = {
        "tags": list(tags) if tags else ["cli", "rag"],
        "run_name": f"ask_cli_{session_id}",
        "metadata": {
            "query": query[:100],
            "session_id": session_id,
            "memory_enabled": memory
        }
    }
    
    try:
        # Initialize graph executor
        executor = RAGGraphExecutor(use_memory=memory)
        
        if stream:
            # Stream execution
            console.print("\n[bold cyan]Streaming execution:[/bold cyan]")
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                task = progress.add_task("Processing...", total=None)
                
                for state_update in executor.stream(query, session_id, config):
                    # Update progress based on state
                    if "planner" in state_update:
                        progress.update(task, description="Planning search strategy...")
                        if state_update["planner"].get("search_plan"):
                            console.print("\n[cyan]Search Plan:[/cyan]")
                            for step in state_update["planner"]["search_plan"]:
                                console.print(f"  • {step}")
                    
                    elif "fts_search" in state_update:
                        progress.update(task, description="Performing full-text search...")
                        results = state_update["fts_search"].get("fts_results", [])
                        if results:
                            console.print(f"  [green]Found {len(results)} FTS results[/green]")
                    
                    elif "vector_search" in state_update:
                        progress.update(task, description="Performing vector search...")
                        results = state_update["vector_search"].get("vector_results", [])
                        if results:
                            console.print(f"  [green]Found {len(results)} vector results[/green]")
                    
                    elif "rrf_fusion" in state_update:
                        progress.update(task, description="Combining results...")
                        results = state_update["rrf_fusion"].get("rrf_results", [])
                        if results:
                            console.print(f"  [green]Combined to {len(results)} final results[/green]")
                    
                    elif "generate_answer" in state_update:
                        progress.update(task, description="Generating answer...")
                    
                    elif "reflect" in state_update:
                        progress.update(task, description="Reflecting on answer...")
                        console.print("  [yellow]Improving answer quality...[/yellow]")
                
                progress.update(task, completed=True)
        
        else:
            # Regular execution
            with console.status("[bold green]Processing your question...") as status:
                result = executor.execute(query, session_id, config)
        
        # Extract and display answer
        if result.get("error"):
            console.print(f"\n[red]Error: {result['error']}[/red]")
            return
        
        answer = result.get("generated_answer")
        if not answer:
            console.print("\n[yellow]No answer generated. Please try rephrasing your question.[/yellow]")
            return
        
        # Format answer
        formatted_answer = format_answer(answer)
        
        # Display results
        console.print("\n" + "="*60)
        console.print(Panel(Markdown(formatted_answer), title="[bold]Answer[/bold]", border_style="green"))
        
        # Display metadata
        if result.get("reflection_count", 0) > 0:
            console.print(f"\n[dim]Answer improved through {result['reflection_count']} reflection(s)[/dim]")
        
        if result.get("processing_time_ms"):
            console.print(f"[dim]Processing time: {result['processing_time_ms']}ms[/dim]")
        
        # Display session info for continuity
        console.print(f"\n[dim]Session ID: {session_id}[/dim]")
        if memory:
            console.print("[dim]Memory enabled - conversation state saved[/dim]")
    
    except Exception as e:
        logger.error(f"Error in ask command: {e}")
        console.print(f"\n[red]An error occurred: {e}[/red]")

@cli.command()
@click.option('--session-id', '-s', help='Session ID to continue')
@click.option('--memory', is_flag=True, default=True, help='Enable conversation memory')
def interactive(session_id, memory):
    """Interactive conversation mode using LangGraph"""
    
    if not session_id:
        session_id = str(uuid.uuid4())
    
    console.print(Panel(
        "[bold cyan]Interactive RAG Mode[/bold cyan]\n"
        f"Session: {session_id}\n"
        f"Memory: {'Enabled' if memory else 'Disabled'}\n"
        "Type 'exit' or 'quit' to end the session",
        title="Welcome"
    ))
    
    executor = RAGGraphExecutor(use_memory=memory)
    
    while True:
        # Get user input
        query = Prompt.ask("\n[bold green]You[/bold green]")
        
        if query.lower() in ['exit', 'quit']:
            console.print("\n[yellow]Ending session...[/yellow]")
            break
        
        # Process query
        config = {
            "tags": ["interactive", "rag"],
            "run_name": f"interactive_{session_id}",
            "metadata": {"session_id": session_id}
        }
        
        # Execute with progress display
        console.print("\n[dim]━━━ Processing your query ━━━[/dim]")
        
        # Use streaming to show progress
        result = {}
        for state_update in executor.stream(query, session_id, config):
            # Show planning phase
            if "planner" in state_update:
                if state_update["planner"].get("search_strategy"):
                    console.print("[cyan]📋 Planning search strategy...[/cyan]")
                    strategies = state_update["planner"]["search_strategy"]
                    if isinstance(strategies, list):
                        for strategy in strategies[:2]:  # Show first 2 strategies
                            console.print(f"   • {strategy}")
            
            # Show search phase
            elif "fts_search" in state_update:
                console.print("[yellow]🔍 Searching documents...[/yellow]")
            
            elif "vector_search" in state_update:
                console.print("[yellow]🧮 Finding similar content...[/yellow]")
            
            elif "rrf_fusion" in state_update:
                results = state_update["rrf_fusion"].get("rrf_results", [])
                if results:
                    console.print(f"[green]✓ Found {len(results)} relevant sources[/green]")
            
            # Show generation phase
            elif "generate_answer" in state_update:
                console.print("[blue]💭 Generating answer...[/blue]")
                result["generated_answer"] = state_update["generate_answer"].get("generated_answer")
            
            # Show reflection phase
            elif "check_reflection" in state_update:
                if state_update["check_reflection"].get("should_reflect"):
                    console.print("[magenta]🔄 Improving answer quality...[/magenta]")
            
            elif "reflect" in state_update:
                reflection_count = state_update["reflect"].get("reflection_count", 0)
                console.print(f"   [dim]Reflection {reflection_count}/3[/dim]")
                result["reflection_count"] = reflection_count
            
            # Update final result
            result.update(state_update)
        
        # Display answer
        answer = result.get("generated_answer") or result.get("generate_answer", {}).get("generated_answer")
        if answer:
            console.print(f"\n[bold blue]Assistant:[/bold blue]")
            console.print(Markdown(answer.answer_text))
            
            # Show reflection info
            if result.get("reflection_count", 0) > 0:
                console.print(f"\n[dim italic]✨ Answer improved through {result['reflection_count']} reflection(s)[/dim italic]")
            
            # Show citations if available
            if answer.citations:
                console.print("\n[dim]Sources:[/dim]")
                for i, citation in enumerate(answer.citations, 1):
                    console.print(f"  [{i}] {citation.title}")

@cli.command()
def graph_info():
    """Display RAG graph structure information"""
    console.print(Panel(
        """[bold cyan]RAG Graph Structure[/bold cyan]
        
Nodes:
  • planner - Plans search strategy
  • fts_search - Full-text search
  • vector_search - Vector similarity search
  • rrf_fusion - Reciprocal Rank Fusion
  • generate_answer - Answer generation
  • check_reflection - Reflection check
  • reflect - Answer improvement

Edges:
  • planner → search nodes (conditional)
  • searches → rrf_fusion
  • rrf_fusion → generate_answer
  • generate_answer → check_reflection
  • check_reflection → reflect/END (conditional)
  • reflect → planner (loop)

Features:
  • Parallel search execution
  • Reflection loop (max 3 iterations)
  • State persistence with checkpointing
  • Full LangSmith tracing support""",
        title="Graph Information"
    ))

@cli.command()
@click.option('--type', 'data_type', type=click.Choice(['manual', 'qa']), required=True)
@click.argument('file_path', type=click.Path(exists=True))
def ingest(data_type, file_path):
    """Ingest documents into the system"""
    try:
        ingestor = create_ingestor(data_type)
        
        with console.status(f"[bold green]Ingesting {data_type} from {file_path}..."):
            result = ingestor.ingest_file(file_path)
        
        if result.success:
            console.print(f"[green]✓ Successfully ingested {result.documents_processed} documents[/green]")
        else:
            console.print(f"[red]✗ Ingestion failed: {result.error_message}[/red]")
    
    except Exception as e:
        logger.error(f"Error in ingest command: {e}")
        console.print(f"[red]Error: {e}[/red]")

@cli.command()
def init_db():
    """Initialize database schema"""
    try:
        db = get_db_manager()
        db.initialize()
        console.print("[green]✓ Database initialized successfully[/green]")
    except Exception as e:
        logger.error(f"Error initializing database: {e}")
        console.print(f"[red]Error: {e}[/red]")

@cli.command()
def config():
    """Display current configuration"""
    settings = get_settings()
    
    table = Table(title="Current Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    
    # LLM settings
    table.add_row("LLM Provider", settings.llm.provider)
    table.add_row("Chat Model", settings.llm.chat_model)
    table.add_row("Embedding Model", settings.llm.embed_model)
    
    # RAG settings
    table.add_row("Top K", str(settings.rag.top_k))
    table.add_row("RRF K", str(settings.rag.rrf_k))
    
    # LangSmith settings
    table.add_row("LangSmith Tracing", os.getenv("LANGSMITH_TRACING", "false"))
    table.add_row("LangSmith Project", os.getenv("LANGSMITH_PROJECT", "Not set"))
    
    console.print(table)

def format_answer(answer: GeneratedAnswer) -> str:
    """Format answer with citations"""
    text = answer.answer_text
    
    # Add citations
    if answer.citations:
        text += "\n\n**参考資料:**\n"
        for i, citation in enumerate(answer.citations, 1):
            text += f"\n{i}. {citation.title}"
            if citation.source_type:
                text += f" ({citation.source_type})"
    
    # Add confidence indicator
    if answer.confidence_score < 0.5:
        text += "\n\n⚠️ *信頼度が低い回答です。追加情報が必要かもしれません。*"
    
    return text

if __name__ == '__main__':
    cli()