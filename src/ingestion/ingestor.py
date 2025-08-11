"""
Main ingestion module for processing and storing documents
"""
import logging
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from tqdm import tqdm

from src.core.config import get_settings
from src.core.database import get_db_manager
from src.utils.text_processor import get_text_processor
from src.llm.embeddings import get_embedding_generator
from src.ingestion.document_loader import (
    DocumentLoader, 
    ManualDocumentProcessor,
    QADocumentProcessor
)

logger = logging.getLogger(__name__)

class DocumentIngestor:
    """Main document ingestion orchestrator"""
    
    def __init__(self):
        self.settings = get_settings()
        self.db = get_db_manager()
        self.text_processor = get_text_processor()
        self.embedding_generator = get_embedding_generator()
        self.loader = DocumentLoader()
        
        # Initialize database connection
        self.db.initialize()
    
    def ingest_manual(self, file_path: Path) -> Dict[str, Any]:
        """Ingest a manual document"""
        batch_id = str(uuid.uuid4())
        start_time = datetime.now()
        
        # Create ingestion log entry
        log_data = {
            'batch_id': batch_id,
            'file_path': str(file_path),
            'file_type': file_path.suffix.lower(),
            'status': 'processing'
        }
        
        try:
            # Load document
            logger.info(f"Loading manual document: {file_path}")
            document = self.loader.load_file(file_path)
            
            # Process based on file type
            if file_path.suffix.lower() == '.pdf':
                processed_docs = ManualDocumentProcessor.process_pdf_manual(document)
            elif file_path.suffix.lower() in ['.html', '.htm']:
                processed_docs = ManualDocumentProcessor.process_html_manual(document)
            elif file_path.suffix.lower() == '.json':
                # Handle JSON format - content is a list or dict
                content_data = document['content']
                if isinstance(content_data, list):
                    # List of documents
                    processed_docs = []
                    for item in content_data:
                        if isinstance(item, dict):
                            processed_docs.append({
                                'title': item.get('title', file_path.stem),
                                'section': item.get('section', ''),
                                'content': item.get('content', ''),
                                'version': item.get('version', '1.0'),
                                'page': item.get('page', 1),
                                'source_path': str(file_path),
                                'file_type': 'json',
                                'meta': {**document.get('metadata', {}), **item}
                            })
                elif isinstance(content_data, dict):
                    # Single document
                    processed_docs = [{
                        'title': content_data.get('title', file_path.stem),
                        'content': content_data.get('content', str(content_data)),
                        'source_path': str(file_path),
                        'file_type': 'json',
                        'meta': document.get('metadata', {})
                    }]
                else:
                    # Fallback - convert to string
                    processed_docs = [{
                        'title': file_path.stem,
                        'content': str(content_data),
                        'source_path': str(file_path),
                        'file_type': 'json',
                        'meta': document.get('metadata', {})
                    }]
            else:
                # Generic text processing
                processed_docs = [{
                    'title': file_path.stem,
                    'content': document['content'],
                    'source_path': str(file_path),
                    'file_type': file_path.suffix.lower(),
                    'meta': document.get('metadata', {})
                }]
            
            # Process and store chunks
            total_chunks = 0
            processed_chunks = 0
            failed_chunks = 0
            
            for doc in tqdm(processed_docs, desc="Processing manual chunks"):
                # Chunk the content
                chunks = self.text_processor.chunk_text(
                    doc['content'],
                    chunk_size=self.settings.rag.chunk_size,
                    overlap=self.settings.rag.chunk_overlap
                )
                
                total_chunks += len(chunks)
                
                for chunk in chunks:
                    try:
                        # Prepare document data
                        doc_data = {
                            'title': doc.get('title'),
                            'section': doc.get('section'),
                            'page': doc.get('page'),
                            'version': doc.get('version'),
                            'content': chunk['text'],
                            'tokens': chunk['tokens'],
                            'chunk_id': chunk['chunk_id'],
                            'chunk_order': chunk['order'],
                            'source_path': doc['source_path'],
                            'file_type': doc.get('file_type'),
                            'meta': doc.get('meta', {})
                        }
                        
                        # Insert into database
                        doc_id = self.db.insert_manual_doc(doc_data)
                        processed_chunks += 1
                        
                    except Exception as e:
                        logger.error(f"Failed to process chunk: {e}")
                        failed_chunks += 1
            
            # Update ingestion log
            log_data.update({
                'total_chunks': total_chunks,
                'processed_chunks': processed_chunks,
                'failed_chunks': failed_chunks,
                'status': 'completed' if failed_chunks == 0 else 'completed_with_errors',
                'duration_seconds': (datetime.now() - start_time).total_seconds()
            })
            
            logger.info(f"Manual ingestion completed: {processed_chunks}/{total_chunks} chunks processed")
            
            return log_data
            
        except Exception as e:
            logger.error(f"Manual ingestion failed: {e}")
            log_data.update({
                'status': 'failed',
                'error_message': str(e),
                'duration_seconds': (datetime.now() - start_time).total_seconds()
            })
            raise
    
    def ingest_qa(self, file_path: Path) -> Dict[str, Any]:
        """Ingest QA pairs"""
        batch_id = str(uuid.uuid4())
        start_time = datetime.now()
        
        # Create ingestion log entry
        log_data = {
            'batch_id': batch_id,
            'file_path': str(file_path),
            'file_type': file_path.suffix.lower(),
            'status': 'processing'
        }
        
        try:
            # Load document
            logger.info(f"Loading QA document: {file_path}")
            document = self.loader.load_file(file_path)
            
            # Process based on file type
            if file_path.suffix.lower() == '.csv':
                qa_pairs = QADocumentProcessor.process_csv_qa(document)
            elif file_path.suffix.lower() == '.json':
                qa_pairs = QADocumentProcessor.process_json_qa(document)
            else:
                raise ValueError(f"Unsupported QA file type: {file_path.suffix}")
            
            # Process and store QA pairs
            total_qa = len(qa_pairs)
            processed_qa = 0
            failed_qa = 0
            vectors_created = 0
            
            # Prepare texts for batch embedding
            texts_to_embed = []
            for qa in qa_pairs:
                concat_text = f"{qa['question']} {qa['answer']}"
                texts_to_embed.append(concat_text)
            
            # Generate embeddings in batch
            logger.info(f"Generating embeddings for {len(texts_to_embed)} QA pairs...")
            embeddings = self.embedding_generator.generate_embeddings_batch(
                texts_to_embed,
                batch_size=self.settings.ingestion.batch_size
            )
            
            # Store QA pairs with embeddings
            for qa, embedding in tqdm(zip(qa_pairs, embeddings), 
                                     total=total_qa, 
                                     desc="Storing QA pairs"):
                try:
                    # Prepare QA data
                    qa_data = {
                        'question': qa['question'],
                        'answer': qa['answer'],
                        'category': qa.get('category'),
                        'tags': qa.get('tags', []),
                        'embedding': embedding,
                        'source_system': qa.get('source_system'),
                        'source_id': qa.get('source_id'),
                        'meta': qa.get('meta', {})
                    }
                    
                    # Insert into database
                    qa_id = self.db.insert_qa_pair(qa_data)
                    processed_qa += 1
                    
                    if embedding:
                        vectors_created += 1
                    
                except Exception as e:
                    logger.error(f"Failed to process QA pair: {e}")
                    failed_qa += 1
            
            # Update ingestion log
            log_data.update({
                'total_chunks': total_qa,  # Using chunks field for QA count
                'processed_chunks': processed_qa,
                'failed_chunks': failed_qa,
                'vectors_created': vectors_created,
                'status': 'completed' if failed_qa == 0 else 'completed_with_errors',
                'duration_seconds': (datetime.now() - start_time).total_seconds()
            })
            
            logger.info(f"QA ingestion completed: {processed_qa}/{total_qa} pairs processed, "
                       f"{vectors_created} vectors created")
            
            return log_data
            
        except Exception as e:
            logger.error(f"QA ingestion failed: {e}")
            log_data.update({
                'status': 'failed',
                'error_message': str(e),
                'duration_seconds': (datetime.now() - start_time).total_seconds()
            })
            raise
    
    def ingest_directory(self, directory: Path, doc_type: str = 'manual') -> List[Dict[str, Any]]:
        """Ingest all documents from a directory"""
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")
        
        results = []
        
        # Determine file extensions based on document type
        if doc_type == 'manual':
            extensions = ['.pdf', '.html', '.htm', '.txt']
            ingest_func = self.ingest_manual
        elif doc_type == 'qa':
            extensions = ['.csv', '.json']
            ingest_func = self.ingest_qa
        else:
            raise ValueError(f"Unknown document type: {doc_type}")
        
        # Process each file
        files = [f for f in directory.iterdir() 
                if f.is_file() and f.suffix.lower() in extensions]
        
        logger.info(f"Found {len(files)} {doc_type} files to ingest")
        
        for file_path in files:
            try:
                result = ingest_func(file_path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to ingest {file_path}: {e}")
                results.append({
                    'file_path': str(file_path),
                    'status': 'failed',
                    'error': str(e)
                })
        
        return results
    
    def update_indexes(self):
        """Update database indexes and statistics"""
        logger.info("Updating database indexes...")
        self.db.update_index_stats()
        logger.info("Index update completed")
    
    def get_ingestion_stats(self) -> Dict[str, Any]:
        """Get ingestion statistics"""
        with self.db.get_cursor() as cur:
            # Get document counts
            cur.execute("""
                SELECT 
                    (SELECT COUNT(*) FROM manual_docs WHERE is_active = TRUE) as manual_count,
                    (SELECT COUNT(*) FROM qa_pairs WHERE is_active = TRUE) as qa_count,
                    (SELECT COUNT(DISTINCT source_path) FROM manual_docs) as unique_manuals,
                    (SELECT COUNT(DISTINCT source_system) FROM qa_pairs) as unique_qa_sources
            """)
            counts = cur.fetchone()
            
            # Get recent ingestion logs
            cur.execute("""
                SELECT status, COUNT(*) as count
                FROM ingestion_logs
                WHERE started_at > CURRENT_TIMESTAMP - INTERVAL '7 days'
                GROUP BY status
            """)
            recent_logs = cur.fetchall()
            
            return {
                'document_counts': counts,
                'recent_ingestions': recent_logs,
                'cache_stats': self.embedding_generator.get_cache_stats() 
                    if hasattr(self.embedding_generator, 'get_cache_stats') else None
            }

# Convenience function
def create_ingestor() -> DocumentIngestor:
    """Create and return a document ingestor instance"""
    return DocumentIngestor()