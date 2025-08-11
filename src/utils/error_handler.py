"""
Unified error handling utilities for the RAG system
"""
import logging
import time
from typing import Any, Callable, Optional, Type, TypeVar, Union
from functools import wraps
from dataclasses import dataclass

logger = logging.getLogger(__name__)

T = TypeVar('T')

@dataclass
class RetryConfig:
    """Configuration for retry logic"""
    max_attempts: int = 3
    initial_delay: float = 1.0
    max_delay: float = 30.0
    exponential_base: float = 2.0
    jitter: bool = True

class RAGError(Exception):
    """Base exception for RAG system"""
    pass

class DatabaseError(RAGError):
    """Database-related errors"""
    pass

class LLMError(RAGError):
    """LLM-related errors"""
    pass

class EmbeddingError(RAGError):
    """Embedding generation errors"""
    pass

class SearchError(RAGError):
    """Search-related errors"""
    pass

class ValidationError(RAGError):
    """Input validation errors"""
    pass

def with_retry(
    exceptions: Union[Type[Exception], tuple] = Exception,
    config: Optional[RetryConfig] = None
) -> Callable:
    """
    Decorator for adding retry logic to functions
    
    Args:
        exceptions: Exception types to catch and retry
        config: Retry configuration
    """
    if config is None:
        config = RetryConfig()
    
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            delay = config.initial_delay
            
            for attempt in range(config.max_attempts):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt == config.max_attempts - 1:
                        logger.error(
                            f"{func.__name__} failed after {config.max_attempts} attempts: {e}",
                            exc_info=True
                        )
                        raise
                    
                    # Calculate delay with exponential backoff
                    if config.jitter:
                        import random
                        jitter_delay = delay * (0.5 + random.random())
                    else:
                        jitter_delay = delay
                    
                    logger.warning(
                        f"{func.__name__} attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {jitter_delay:.2f} seconds..."
                    )
                    
                    time.sleep(jitter_delay)
                    delay = min(delay * config.exponential_base, config.max_delay)
            
            # This should never be reached, but just in case
            if last_exception:
                raise last_exception
                
        return wrapper
    return decorator

def handle_error(
    error: Exception,
    context: str,
    raise_error: bool = True,
    default_return: Any = None
) -> Any:
    """
    Unified error handling function
    
    Args:
        error: The exception that occurred
        context: Context description for logging
        raise_error: Whether to re-raise the error
        default_return: Default value to return if not raising
    
    Returns:
        Default return value if not raising, otherwise raises
    """
    error_type = type(error).__name__
    error_msg = str(error)
    
    # Log based on error type
    if isinstance(error, ValidationError):
        logger.warning(f"{context} - Validation error: {error_msg}")
    elif isinstance(error, (LLMError, EmbeddingError)):
        logger.error(f"{context} - AI service error: {error_msg}")
    elif isinstance(error, DatabaseError):
        logger.error(f"{context} - Database error: {error_msg}")
    elif isinstance(error, SearchError):
        logger.error(f"{context} - Search error: {error_msg}")
    else:
        logger.error(f"{context} - Unexpected error ({error_type}): {error_msg}", exc_info=True)
    
    if raise_error:
        raise
    
    return default_return

def safe_execute(
    func: Callable[..., T],
    *args,
    context: str = "",
    default_return: Optional[T] = None,
    raise_on_error: bool = False,
    **kwargs
) -> Optional[T]:
    """
    Safely execute a function with error handling
    
    Args:
        func: Function to execute
        args: Positional arguments for the function
        context: Context for error logging
        default_return: Default value to return on error
        raise_on_error: Whether to raise exceptions
        kwargs: Keyword arguments for the function
    
    Returns:
        Function result or default_return on error
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        context_str = context or f"executing {func.__name__}"
        return handle_error(e, context_str, raise_on_error, default_return)

class ErrorContext:
    """Context manager for error handling"""
    
    def __init__(
        self,
        context: str,
        raise_on_error: bool = True,
        default_return: Any = None
    ):
        self.context = context
        self.raise_on_error = raise_on_error
        self.default_return = default_return
        self.error = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_val is not None:
            self.error = exc_val
            handle_error(
                exc_val,
                self.context,
                self.raise_on_error,
                self.default_return
            )
            return not self.raise_on_error
        return True