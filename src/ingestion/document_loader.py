"""
Document loader for various file formats
"""
import logging
import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
import PyPDF2
from bs4 import BeautifulSoup
import html2text
import chardet

logger = logging.getLogger(__name__)

class DocumentLoader:
    """Load documents from various file formats"""
    
    def __init__(self):
        self.html_converter = html2text.HTML2Text()
        self.html_converter.ignore_links = False
        self.html_converter.ignore_images = True
        self.html_converter.ignore_emphasis = False
        self.html_converter.body_width = 0  # No line wrapping
    
    def load_file(self, file_path: Path) -> Dict[str, Any]:
        """Load a file and extract content based on file type"""
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_type = file_path.suffix.lower()
        
        if file_type == '.pdf':
            return self.load_pdf(file_path)
        elif file_type in ['.html', '.htm']:
            return self.load_html(file_path)
        elif file_type == '.txt':
            return self.load_text(file_path)
        elif file_type == '.csv':
            return self.load_csv(file_path)
        elif file_type == '.json':
            return self.load_json(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    
    def load_pdf(self, file_path: Path) -> Dict[str, Any]:
        """Load PDF file and extract text"""
        try:
            content_pages = []
            metadata = {
                'file_type': 'pdf',
                'source_path': str(file_path),
                'file_name': file_path.name
            }
            
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                metadata['total_pages'] = len(pdf_reader.pages)
                
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    text = page.extract_text()
                    if text.strip():
                        content_pages.append({
                            'page': page_num,
                            'content': text.strip()
                        })
                
                # Extract document info if available
                if pdf_reader.metadata:
                    metadata['pdf_metadata'] = {
                        'title': pdf_reader.metadata.get('/Title', ''),
                        'author': pdf_reader.metadata.get('/Author', ''),
                        'subject': pdf_reader.metadata.get('/Subject', ''),
                        'creator': pdf_reader.metadata.get('/Creator', '')
                    }
            
            return {
                'content': '\n\n'.join([p['content'] for p in content_pages]),
                'pages': content_pages,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {e}")
            raise
    
    def load_html(self, file_path: Path) -> Dict[str, Any]:
        """Load HTML file and extract text"""
        try:
            # Detect encoding
            with open(file_path, 'rb') as file:
                raw_data = file.read()
                result = chardet.detect(raw_data)
                encoding = result['encoding'] or 'utf-8'
            
            # Read with detected encoding
            with open(file_path, 'r', encoding=encoding) as file:
                html_content = file.read()
            
            # Parse HTML
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Extract metadata
            metadata = {
                'file_type': 'html',
                'source_path': str(file_path),
                'file_name': file_path.name,
                'encoding': encoding
            }
            
            # Extract title
            if soup.title:
                metadata['title'] = soup.title.string
            
            # Extract meta tags
            meta_tags = {}
            for meta in soup.find_all('meta'):
                if meta.get('name'):
                    meta_tags[meta['name']] = meta.get('content', '')
                elif meta.get('property'):
                    meta_tags[meta['property']] = meta.get('content', '')
            
            if meta_tags:
                metadata['meta_tags'] = meta_tags
            
            # Convert to markdown
            markdown_content = self.html_converter.handle(html_content)
            
            # Also extract plain text
            text_content = soup.get_text(separator='\n', strip=True)
            
            return {
                'content': markdown_content,
                'plain_text': text_content,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Failed to load HTML {file_path}: {e}")
            raise
    
    def load_text(self, file_path: Path) -> Dict[str, Any]:
        """Load plain text file"""
        try:
            # Detect encoding
            with open(file_path, 'rb') as file:
                raw_data = file.read()
                result = chardet.detect(raw_data)
                encoding = result['encoding'] or 'utf-8'
            
            # Read with detected encoding
            with open(file_path, 'r', encoding=encoding) as file:
                content = file.read()
            
            metadata = {
                'file_type': 'txt',
                'source_path': str(file_path),
                'file_name': file_path.name,
                'encoding': encoding,
                'size_bytes': file_path.stat().st_size
            }
            
            return {
                'content': content,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Failed to load text file {file_path}: {e}")
            raise
    
    def load_csv(self, file_path: Path) -> Dict[str, Any]:
        """Load CSV file as QA pairs or structured data"""
        try:
            rows = []
            
            # Detect encoding
            with open(file_path, 'rb') as file:
                raw_data = file.read()
                result = chardet.detect(raw_data)
                encoding = result['encoding'] or 'utf-8'
            
            with open(file_path, 'r', encoding=encoding) as file:
                # Detect delimiter
                sample = file.read(1024)
                file.seek(0)
                sniffer = csv.Sniffer()
                delimiter = sniffer.sniff(sample).delimiter
                
                # Read CSV
                csv_reader = csv.DictReader(file, delimiter=delimiter)
                headers = csv_reader.fieldnames
                
                for row in csv_reader:
                    rows.append(row)
            
            metadata = {
                'file_type': 'csv',
                'source_path': str(file_path),
                'file_name': file_path.name,
                'encoding': encoding,
                'headers': headers,
                'row_count': len(rows),
                'delimiter': delimiter
            }
            
            return {
                'content': rows,  # List of dictionaries
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Failed to load CSV {file_path}: {e}")
            raise
    
    def load_json(self, file_path: Path) -> Dict[str, Any]:
        """Load JSON file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
            
            metadata = {
                'file_type': 'json',
                'source_path': str(file_path),
                'file_name': file_path.name,
                'size_bytes': file_path.stat().st_size
            }
            
            # If it's a list of QA pairs or documents
            if isinstance(data, list):
                metadata['item_count'] = len(data)
            elif isinstance(data, dict):
                metadata['keys'] = list(data.keys())
            
            return {
                'content': data,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Failed to load JSON {file_path}: {e}")
            raise
    
    def load_directory(self, directory: Path, extensions: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Load all supported files from a directory"""
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")
        
        supported_extensions = extensions or ['.pdf', '.html', '.htm', '.txt', '.csv', '.json']
        documents = []
        
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                try:
                    doc = self.load_file(file_path)
                    documents.append(doc)
                    logger.info(f"Loaded: {file_path.name}")
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {e}")
                    continue
        
        logger.info(f"Loaded {len(documents)} documents from {directory}")
        return documents

class ManualDocumentProcessor:
    """Process manual documents for ingestion"""
    
    @staticmethod
    def process_pdf_manual(document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process PDF manual into structured chunks"""
        processed_docs = []
        metadata = document['metadata']
        
        if 'pages' in document:
            for page_data in document['pages']:
                doc_entry = {
                    'title': metadata.get('pdf_metadata', {}).get('title', metadata['file_name']),
                    'section': f"Page {page_data['page']}",
                    'page': page_data['page'],
                    'version': None,  # Could extract from filename or metadata
                    'content': page_data['content'],
                    'source_path': metadata['source_path'],
                    'file_type': 'pdf',
                    'meta': {
                        'original_metadata': metadata.get('pdf_metadata', {})
                    }
                }
                processed_docs.append(doc_entry)
        else:
            # Single document
            doc_entry = {
                'title': metadata.get('pdf_metadata', {}).get('title', metadata['file_name']),
                'section': None,
                'page': None,
                'version': None,
                'content': document['content'],
                'source_path': metadata['source_path'],
                'file_type': 'pdf',
                'meta': metadata
            }
            processed_docs.append(doc_entry)
        
        return processed_docs
    
    @staticmethod
    def process_html_manual(document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process HTML manual into structured chunks"""
        metadata = document['metadata']
        
        doc_entry = {
            'title': metadata.get('title', metadata['file_name']),
            'section': None,
            'page': None,
            'version': None,
            'content': document['content'],  # Markdown version
            'source_path': metadata['source_path'],
            'file_type': 'html',
            'meta': {
                'meta_tags': metadata.get('meta_tags', {}),
                'encoding': metadata.get('encoding')
            }
        }
        
        return [doc_entry]

class QADocumentProcessor:
    """Process QA documents for ingestion"""
    
    @staticmethod
    def process_csv_qa(document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process CSV file as QA pairs"""
        qa_pairs = []
        rows = document['content']
        metadata = document['metadata']
        
        for idx, row in enumerate(rows):
            # Try to identify question and answer columns
            question = None
            answer = None
            
            # Common column names for question
            for q_col in ['question', 'Question', 'Q', 'query', 'Query', '質問']:
                if q_col in row:
                    question = row[q_col]
                    break
            
            # Common column names for answer
            for a_col in ['answer', 'Answer', 'A', 'response', 'Response', '回答']:
                if a_col in row:
                    answer = row[a_col]
                    break
            
            if question and answer:
                qa_entry = {
                    'question': question,
                    'answer': answer,
                    'category': row.get('category', row.get('Category', None)),
                    'tags': row.get('tags', '').split(',') if 'tags' in row else [],
                    'source_system': 'csv_import',
                    'source_id': f"{metadata['file_name']}_{idx}",
                    'meta': {
                        'row_index': idx,
                        'file_name': metadata['file_name'],
                        'additional_fields': {k: v for k, v in row.items() 
                                            if k not in ['question', 'answer', 'category', 'tags']}
                    }
                }
                qa_pairs.append(qa_entry)
        
        return qa_pairs
    
    @staticmethod
    def process_json_qa(document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process JSON file as QA pairs"""
        qa_pairs = []
        data = document['content']
        metadata = document['metadata']
        
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if isinstance(item, dict) and 'question' in item and 'answer' in item:
                    qa_entry = {
                        'question': item['question'],
                        'answer': item['answer'],
                        'category': item.get('category'),
                        'tags': item.get('tags', []),
                        'source_system': 'json_import',
                        'source_id': f"{metadata['file_name']}_{idx}",
                        'meta': {
                            'item_index': idx,
                            'file_name': metadata['file_name'],
                            'additional_fields': {k: v for k, v in item.items() 
                                                if k not in ['question', 'answer', 'category', 'tags']}
                        }
                    }
                    qa_pairs.append(qa_entry)
        
        return qa_pairs