"""
Database connection and management for XYZ System Helpdesk Agent
"""
import asyncio
import logging
from contextlib import asynccontextmanager, contextmanager
from typing import Optional, List, Dict, Any, AsyncGenerator, Generator
import asyncpg
import psycopg2
from psycopg2.extras import RealDictCursor, Json
from psycopg2.pool import SimpleConnectionPool
import numpy as np
from pgvector.psycopg2 import register_vector

from src.core.config import get_settings

logger = logging.getLogger(__name__)

class DatabaseManager:
    """Synchronous database manager using psycopg2"""
    
    def __init__(self):
        self.settings = get_settings()
        self.pool: Optional[SimpleConnectionPool] = None
        self._initialized = False
    
    def initialize(self):
        """Initialize database connection pool"""
        if self._initialized:
            return
        
        try:
            conn_string = self.settings.get_db_connection_string()
            # Add client_encoding to ensure UTF-8
            if '?' in conn_string:
                conn_string += '&client_encoding=utf8'
            else:
                conn_string += '?client_encoding=utf8'
            
            self.pool = SimpleConnectionPool(
                1,  # Min connections
                self.settings.database.pool_size,  # Max connections
                conn_string
            )
            
            # Register pgvector extension using a direct connection
            conn = self.pool.getconn()
            try:
                register_vector(conn)
                
                # Set search path
                with conn.cursor() as cur:
                    cur.execute(f"SET search_path TO {self.settings.database.schema}, public")
                    conn.commit()
            finally:
                self.pool.putconn(conn)
            
            self._initialized = True
            logger.info("Database connection pool initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
    
    def close(self):
        """Close database connection pool"""
        if self.pool:
            self.pool.closeall()
            self._initialized = False
            logger.info("Database connection pool closed")
    
    @contextmanager
    def get_connection(self) -> Generator[psycopg2.extensions.connection, None, None]:
        """Get database connection from pool"""
        if not self._initialized:
            raise RuntimeError("Database pool not initialized. Call initialize() first.")
        
        conn = self.pool.getconn()
        try:
            yield conn
        finally:
            self.pool.putconn(conn)
    
    @contextmanager
    def get_cursor(self, dict_cursor: bool = True) -> Generator[psycopg2.extensions.cursor, None, None]:
        """Get database cursor"""
        with self.get_connection() as conn:
            cursor_factory = RealDictCursor if dict_cursor else None
            with conn.cursor(cursor_factory=cursor_factory) as cur:
                # Set search path for this session
                cur.execute(f"SET search_path TO {self.settings.database.schema}, public")
                yield cur
    
    def execute(self, query: str, params: Optional[tuple] = None, fetch: bool = False) -> Optional[List[Dict]]:
        """Execute a query"""
        with self.get_cursor() as cur:
            cur.execute(query, params)
            
            if fetch:
                return cur.fetchall()
            
            cur.connection.commit()
            return None
    
    def execute_many(self, query: str, params_list: List[tuple]) -> None:
        """Execute multiple queries"""
        with self.get_cursor() as cur:
            cur.executemany(query, params_list)
            cur.connection.commit()
    
    def insert_manual_doc(self, doc_data: Dict[str, Any]) -> str:
        """Insert a manual document"""
        query = """
            INSERT INTO manual_docs (
                title, section, page, version, content, tokens,
                chunk_id, chunk_order, source_path, file_type, meta
            ) VALUES (
                %(title)s, %(section)s, %(page)s, %(version)s, %(content)s, %(tokens)s,
                %(chunk_id)s, %(chunk_order)s, %(source_path)s, %(file_type)s, %(meta)s
            )
            ON CONFLICT (source_path, chunk_id) 
            DO UPDATE SET
                content = EXCLUDED.content,
                tokens = EXCLUDED.tokens,
                updated_at = CURRENT_TIMESTAMP,
                is_deprecated = FALSE
            RETURNING doc_id
        """
        
        # Convert meta to Json if it's a dict
        if isinstance(doc_data.get('meta'), dict):
            doc_data['meta'] = Json(doc_data['meta'])
        
        with self.get_cursor() as cur:
            cur.execute(query, doc_data)
            result = cur.fetchone()
            cur.connection.commit()
            return result['doc_id']
    
    def insert_qa_pair(self, qa_data: Dict[str, Any]) -> str:
        """Insert a QA pair with embedding"""
        query = """
            INSERT INTO qa_pairs (
                question, answer, category, tags, embedding_json,
                source_system, source_id, meta
            ) VALUES (
                %(question)s, %(answer)s, %(category)s, %(tags)s, %(embedding_json)s,
                %(source_system)s, %(source_id)s, %(meta)s
            )
            ON CONFLICT (source_system, source_id) 
            DO UPDATE SET
                question = EXCLUDED.question,
                answer = EXCLUDED.answer,
                embedding_json = EXCLUDED.embedding_json,
                updated_at = CURRENT_TIMESTAMP,
                is_active = TRUE
            RETURNING qa_id
        """
        
        # Convert embedding to JSON format if it's a numpy array or list
        if 'embedding' in qa_data:
            if isinstance(qa_data['embedding'], (list, np.ndarray)):
                qa_data['embedding_json'] = Json(np.array(qa_data['embedding']).tolist())
            del qa_data['embedding']
        
        # Convert meta to Json if it's a dict
        if isinstance(qa_data.get('meta'), dict):
            qa_data['meta'] = Json(qa_data['meta'])
        
        with self.get_cursor() as cur:
            cur.execute(query, qa_data)
            result = cur.fetchone()
            cur.connection.commit()
            return result['qa_id']
    
    def search_manual_fts(self, query_tokens: str, limit: int = 10) -> List[Dict]:
        """Full-text search on manual documents"""
        query = """
            SELECT 
                doc_id, title, section, page, version, content,
                source_path, updated_at,
                ts_rank(to_tsvector('simple', COALESCE(tokens, '')), 
                       plainto_tsquery('simple', %s)) as rank
            FROM manual_docs
            WHERE is_active = TRUE AND is_deprecated = FALSE
                AND to_tsvector('simple', COALESCE(tokens, '')) @@ 
                    plainto_tsquery('simple', %s)
            ORDER BY rank DESC, updated_at DESC
            LIMIT %s
        """
        
        return self.execute(query, (query_tokens, query_tokens, limit), fetch=True)
    
    def search_qa_vector(self, embedding: List[float], limit: int = 10) -> List[Dict]:
        """Vector similarity search on QA pairs"""
        query = """
            SELECT 
                qa_id, question, answer, category, tags,
                source_system, source_id, updated_at,
                1 - (embedding <=> %s::vector) as similarity
            FROM qa_pairs
            WHERE is_active = TRUE AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        
        embedding_str = str(embedding)
        return self.execute(query, (embedding_str, embedding_str, limit), fetch=True)
    
    def update_index_stats(self):
        """Update IVFFLAT index statistics"""
        queries = [
            "ANALYZE manual_docs;",
            "ANALYZE qa_pairs;"
        ]
        
        for query in queries:
            self.execute(query)
        
        logger.info("Index statistics updated")

class AsyncDatabaseManager:
    """Asynchronous database manager using asyncpg"""
    
    def __init__(self):
        self.settings = get_settings()
        self.pool: Optional[asyncpg.Pool] = None
    
    async def initialize(self):
        """Initialize async database connection pool"""
        if self.pool:
            return
        
        try:
            self.pool = await asyncpg.create_pool(
                self.settings.database.url,
                min_size=1,
                max_size=self.settings.database.pool_size,
                command_timeout=self.settings.database.statement_timeout / 1000,
                server_settings={
                    'search_path': f'{self.settings.database.schema}, public'
                }
            )
            
            # Register pgvector types
            async with self.pool.acquire() as conn:
                await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            
            logger.info("Async database pool initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize async database: {e}")
            raise
    
    async def close(self):
        """Close async database pool"""
        if self.pool:
            await self.pool.close()
            self.pool = None
            logger.info("Async database pool closed")
    
    @asynccontextmanager
    async def get_connection(self) -> AsyncGenerator[asyncpg.Connection, None]:
        """Get async database connection"""
        if not self.pool:
            await self.initialize()
        
        async with self.pool.acquire() as conn:
            yield conn
    
    async def execute(self, query: str, *args) -> Optional[List[asyncpg.Record]]:
        """Execute async query"""
        async with self.get_connection() as conn:
            return await conn.fetch(query, *args)
    
    async def execute_many(self, query: str, args_list: List[tuple]) -> None:
        """Execute multiple async queries"""
        async with self.get_connection() as conn:
            await conn.executemany(query, args_list)
    
    async def search_manual_fts_async(self, query_tokens: str, limit: int = 10) -> List[Dict]:
        """Async full-text search on manual documents"""
        query = """
            SELECT 
                doc_id, title, section, page, version, content,
                source_path, updated_at,
                ts_rank(to_tsvector('simple', COALESCE(tokens, '')), 
                       plainto_tsquery('simple', $1)) as rank
            FROM manual_docs
            WHERE is_active = TRUE AND is_deprecated = FALSE
                AND to_tsvector('simple', COALESCE(tokens, '')) @@ 
                    plainto_tsquery('simple', $1)
            ORDER BY rank DESC, updated_at DESC
            LIMIT $2
        """
        
        records = await self.execute(query, query_tokens, limit)
        return [dict(record) for record in records]
    
    async def search_qa_vector_async(self, embedding: List[float], limit: int = 10) -> List[Dict]:
        """Async vector similarity search on QA pairs"""
        query = """
            SELECT 
                qa_id, question, answer, category, tags,
                source_system, source_id, updated_at,
                1 - (embedding <=> $1::vector) as similarity
            FROM qa_pairs
            WHERE is_active = TRUE AND embedding IS NOT NULL
            ORDER BY embedding <=> $1::vector
            LIMIT $2
        """
        
        records = await self.execute(query, embedding, limit)
        return [dict(record) for record in records]

# Global database manager instances
db_manager = DatabaseManager()
async_db_manager = AsyncDatabaseManager()

def get_db_manager() -> DatabaseManager:
    """Get synchronous database manager instance"""
    return db_manager

def get_async_db_manager() -> AsyncDatabaseManager:
    """Get asynchronous database manager instance"""
    return async_db_manager