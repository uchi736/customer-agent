#!/usr/bin/env python
"""
XYZ System Helpdesk Agent - Main Application
"""
from dotenv import load_dotenv
load_dotenv(override=False)

import click
import logging
import sys
import os

# Set UTF-8 encoding for Windows
if sys.platform == "win32":
    import subprocess
    subprocess.run("chcp 65001", shell=True, capture_output=True)
from pathlib import Path
from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.progress import track
from rich.panel import Panel
from rich.markdown import Markdown
import uuid

from src.core.config import get_settings
from src.core.database import get_db_manager
from src.ingestion.ingestor import create_ingestor
from src.rag.search_engine import get_search_engine
from src.llm.answer_generator import get_answer_generator, get_plan_generator

# Initialize Rich console
console = Console()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@click.group()
@click.option('--debug', is_flag=True, help='Enable debug mode')
def cli(debug):
    """XYZ System Helpdesk Agent CLI"""
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Get settings (validation will be done per-command as needed)
    settings = get_settings()

@cli.command()
@click.option('--query', '-q', prompt='Enter your question', help='Question to ask')
@click.option('--top-k', '-k', default=3, help='Number of results to retrieve')
@click.option('--search-type', type=click.Choice(['hybrid', 'fts', 'vector']), default='hybrid')
@click.option('--no-reflection', is_flag=True, help='Disable answer reflection')
def ask(query, top_k, search_type, no_reflection):
    """Ask a question and get an answer"""
    session_id = str(uuid.uuid4())
    try:
        with console.status("[bold green]Processing your question...") as status:
            # Initialize components
            search_engine = get_search_engine()
            answer_generator = get_answer_generator()
            
            # Generate plan
            status.update("[bold green]Planning search strategy...")
            planner = get_plan_generator()
            plan_steps = planner.generate_plan(query)
            
            if plan_steps:
                console.print("\n[cyan]Search Plan:[/cyan]")
                for i, step in enumerate(plan_steps, 1):
                    console.print(f"  {i}. {step}")
            
            # Search for relevant information
            status.update("[bold green]Searching for relevant information...")
            search_results = search_engine.search(query, top_k=top_k, search_type=search_type)
            
            if not search_results:
                console.print("\n[yellow]No relevant information found. Please try rephrasing your question.[/yellow]")
                return
            
            console.print(f"\n[green]Found {len(search_results)} relevant sources[/green]")
            
            # Generate answer
            status.update("[bold green]Generating answer...")
            generated_answer = answer_generator.generate_answer(
                query=query,
                search_results=search_results,
                enable_reflection=not no_reflection
            )
            
            # Format and display answer
            formatted_answer = answer_generator.format_answer_with_citations(generated_answer)
            
        # Display results
        console.print("\n" + "="*60)
        console.print(Panel(Markdown(formatted_answer), title="[bold]Answer[/bold]", border_style="green"))
        
        # Display metadata
        metadata_table = Table(title="Processing Metadata", show_header=False)
        metadata_table.add_column("Metric", style="cyan")
        metadata_table.add_column("Value", style="white")
        
        metadata_table.add_row("Session ID", session_id)
        metadata_table.add_row("Confidence Score", f"{generated_answer.confidence_score:.2%}")
        metadata_table.add_row("Processing Time", f"{generated_answer.processing_time:.2f}s")
        
        if generated_answer.reflection_count > 0:
            metadata_table.add_row("Reflection Iterations", str(generated_answer.reflection_count))
        
        console.print("\n", metadata_table)
        
        # Log search for analytics
        search_engine.log_search(query, search_results, session_id)
    except Exception as e:
        console.print(f"\n[red]An unexpected error occurred: {e}[/red]")
        logger.error(f"Error in 'ask' command: {e}", exc_info=True)

@cli.command()
@click.argument('file_path', type=click.Path(exists=True))
@click.option('--type', 'doc_type', type=click.Choice(['manual', 'qa']), required=True)
def ingest(file_path, doc_type):
    """Ingest a document or QA file"""
    file_path = Path(file_path)
    
    console.print(f"[bold]Ingesting {doc_type} file:[/bold] {file_path}")
    
    try:
        ingestor = create_ingestor()
        
        if doc_type == 'manual':
            result = ingestor.ingest_manual(file_path)
        else:
            result = ingestor.ingest_qa(file_path)
        
        # Display results
        if result['status'] == 'completed':
            console.print(f"[green][OK] Successfully ingested {file_path.name}[/green]")
        else:
            console.print(f"[yellow][WARNING] Ingestion completed with issues[/yellow]")
        
        # Show statistics
        stats_table = Table(title="Ingestion Statistics", show_header=False)
        stats_table.add_column("Metric", style="cyan")
        stats_table.add_column("Value", style="white")
        
        stats_table.add_row("Total Items", str(result.get('total_chunks', 0)))
        stats_table.add_row("Processed", str(result.get('processed_chunks', 0)))
        stats_table.add_row("Failed", str(result.get('failed_chunks', 0)))
        
        if 'vectors_created' in result:
            stats_table.add_row("Vectors Created", str(result['vectors_created']))
        
        stats_table.add_row("Duration", f"{result.get('duration_seconds', 0):.2f}s")
        
        console.print("\n", stats_table)
        
    except Exception as e:
        console.print(f"[red][FAIL] Ingestion failed: {e}[/red]")
        logger.error(f"Ingestion error: {e}", exc_info=True)

@cli.command()
@click.argument('directory', type=click.Path(exists=True, file_okay=False))
@click.option('--type', 'doc_type', type=click.Choice(['manual', 'qa']), required=True)
def ingest_dir(directory, doc_type):
    """Ingest all documents from a directory"""
    directory = Path(directory)
    
    console.print(f"[bold]Ingesting {doc_type} files from:[/bold] {directory}")
    
    try:
        ingestor = create_ingestor()
        results = ingestor.ingest_directory(directory, doc_type=doc_type)
        
        # Summary
        total = len(results)
        succeeded = sum(1 for r in results if r.get('status') in ['completed', 'completed_with_errors'])
        failed = sum(1 for r in results if r.get('status') == 'failed')
        
        console.print(f"\n[bold]Ingestion Summary:[/bold]")
        console.print(f"  Total files: {total}")
        console.print(f"  [green]Succeeded: {succeeded}[/green]")
        if failed > 0:
            console.print(f"  [red]Failed: {failed}[/red]")
        
        # Update indexes
        if succeeded > 0:
            with console.status("[bold]Updating database indexes..."):
                ingestor.update_indexes()
            console.print("[green]✓ Database indexes updated[/green]")
        
    except Exception as e:
        console.print(f"[red]✗ Batch ingestion failed: {e}[/red]")
        logger.error(f"Batch ingestion error: {e}", exc_info=True)

@cli.command()
def stats():
    """Show system statistics"""
    try:
        ingestor = create_ingestor()
        stats = ingestor.get_ingestion_stats()
        
        # Document counts
        console.print("\n[bold]Document Statistics:[/bold]")
        counts = stats['document_counts']
        
        table = Table(show_header=True)
        table.add_column("Type", style="cyan")
        table.add_column("Count", style="white", justify="right")
        
        table.add_row("Manual Documents", str(counts['manual_count']))
        table.add_row("QA Pairs", str(counts['qa_count']))
        table.add_row("Unique Manuals", str(counts['unique_manuals']))
        table.add_row("Unique QA Sources", str(counts['unique_qa_sources']))
        
        console.print(table)
        
        # Recent ingestions
        if stats.get('recent_ingestions'):
            console.print("\n[bold]Recent Ingestion Activity (Last 7 Days):[/bold]")
            for item in stats['recent_ingestions']:
                console.print(f"  {item['status']}: {item['count']}")
        
        # Cache statistics if available
        if stats.get('cache_stats'):
            cache = stats['cache_stats']
            console.print("\n[bold]Embedding Cache Statistics:[/bold]")
            console.print(f"  Cache Size: {cache['cache_size']}")
            console.print(f"  Hit Rate: {cache['hit_rate']:.2%}")
            console.print(f"  Total Requests: {cache['total_requests']}")
        
    except Exception as e:
        console.print(f"[red]Failed to retrieve statistics: {e}[/red]")
        logger.error(f"Statistics error: {e}", exc_info=True)

@cli.command()
def init_db():
    """Initialize database schema"""
    console.print("[bold]Initializing database schema...[/bold]")
    
    # Use no-vector schema for testing (pgvector not available on this RDS)
    schema_file = Path("db/schema_no_vector.sql")
    if not schema_file.exists():
        console.print("[red]Schema file not found: db/schema.sql[/red]")
        return
    
    try:
        db = get_db_manager()
        db.initialize()
        
        # Read and execute schema
        with open(schema_file, 'r', encoding='utf-8') as f:
            schema_sql = f.read()
        
        with console.status("[bold]Creating database objects..."):
            with db.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(schema_sql)
                    conn.commit()
        
        console.print("[green][OK] Database schema initialized successfully[/green]")
        
    except Exception as e:
        console.print(f"[red][ERROR] Database initialization failed: {e}[/red]")
        logger.error(f"Database init error: {e}", exc_info=True)

@cli.command()
def interactive():
    """Start interactive Q&A session"""
    console.print(Panel.fit(
        "[bold cyan]XYZ System Helpdesk Agent[/bold cyan]\n"
        "Interactive Mode - Type 'exit' or 'quit' to end session",
        border_style="cyan"
    ))
    
    search_engine = get_search_engine()
    answer_generator = get_answer_generator()
    session_id = str(uuid.uuid4())
    
    console.print(f"\n[dim]Session ID: {session_id}[/dim]\n")
    
    while True:
        try:
            # Get user input
            query = Prompt.ask("\n[bold green]Your question[/bold green]")
            
            if query.lower() in ['exit', 'quit', 'q']:
                break
            
            if query.lower() in ['help', '?']:
                console.print("[cyan]Commands:[/cyan]")
                console.print("  exit/quit/q - End session")
                console.print("  help/? - Show this help")
                console.print("  clear - Clear screen")
                continue
            
            if query.lower() == 'clear':
                console.clear()
                continue
            
            # Process question
            with console.status("[bold green]Thinking...") as status:
                # Search
                status.update("Searching...")
                search_results = search_engine.search(query)
                
                if not search_results:
                    console.print("[yellow]No relevant information found.[/yellow]")
                    continue
                
                # Generate answer
                status.update("Generating answer...")
                generated_answer = answer_generator.generate_answer(query, search_results)
                formatted_answer = answer_generator.format_answer_with_citations(generated_answer)
            
            # Display answer
            console.print("\n" + "-"*60)
            console.print(Markdown(formatted_answer))
            console.print("-"*60)
            
            # Log search
            search_engine.log_search(query, search_results, session_id)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            logger.error(f"Interactive mode error: {e}", exc_info=True)
    
    console.print("\n[cyan]Thank you for using XYZ System Helpdesk Agent![/cyan]")

@cli.command()
def config():
    """Show current configuration"""
    settings = get_settings()
    
    console.print("\n[bold]Current Configuration:[/bold]\n")
    
    config_table = Table(show_header=True)
    config_table.add_column("Category", style="cyan")
    config_table.add_column("Setting", style="white")
    config_table.add_column("Value", style="yellow")
    
    # LLM settings
    config_table.add_row("LLM", "Provider", settings.llm.provider)
    config_table.add_row("LLM", "Chat Model", settings.llm.chat_model)
    config_table.add_row("LLM", "Embedding Model", settings.llm.embed_model)
    config_table.add_row("LLM", "Temperature", str(settings.llm.temperature))
    
    # Database settings
    config_table.add_row("Database", "Schema", settings.database.schema)
    config_table.add_row("Database", "Pool Size", str(settings.database.pool_size))
    
    # RAG settings
    config_table.add_row("RAG", "Top K", str(settings.rag.top_k))
    config_table.add_row("RAG", "RRF K", str(settings.rag.rrf_k))
    config_table.add_row("RAG", "Chunk Size", str(settings.rag.chunk_size))
    
    # Feature flags
    config_table.add_row("Features", "Reflection", "[OK]" if settings.enable_reflection else "[NO]")
    config_table.add_row("Features", "Cache", "[OK]" if settings.enable_cache else "[NO]")
    config_table.add_row("Features", "Feedback", "[OK]" if settings.enable_feedback else "[NO]")
    
    console.print(config_table)
    
    # Only validate critical settings for the current provider
    if settings.llm.provider == "openai" and not settings.llm.api_key:
        console.print("\n[yellow]Warning: OpenAI API key not configured[/yellow]")
    elif settings.llm.provider == "vertexai":
        if not settings.llm.vertex_project_id:
            console.print("\n[yellow]Warning: Vertex AI project ID not configured[/yellow]")
        if not settings.llm.vertex_credentials_path and not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
            console.print("\n[yellow]Warning: Google Application Credentials not configured[/yellow]")

if __name__ == '__main__':
    cli()
