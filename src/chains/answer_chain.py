"""
LangChain answer generation chains
"""
import logging
from typing import List, Dict, Any, Optional
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import AzureChatOpenAI
from langchain.chains import LLMChain
from langsmith import traceable
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class AnswerWithCitations(BaseModel):
    """Structured answer with citations"""
    answer: str = Field(description="The main answer text")
    citations: List[int] = Field(description="List of source indices used (1-based)")
    confidence: float = Field(description="Confidence score between 0 and 1")
    needs_clarification: bool = Field(description="Whether the question needs clarification")

class AnswerGenerationChain:
    """Chain for generating answers from search results"""
    
    def __init__(self, llm: AzureChatOpenAI):
        """
        Initialize answer generation chain
        
        Args:
            llm: Language model
        """
        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=AnswerWithCitations)
    
    @traceable(name="answer_chain.create_simple_chain")
    def create_simple_chain(self):
        """Create simple answer generation chain"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant answering questions based on provided context.
            Answer in Japanese unless the user asks in English.
            Be concise and accurate. If the context doesn't contain enough information, say so.
            
            Context:
            {context}"""),
            ("user", "{question}")
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        return chain
    
    @traceable(name="answer_chain.create_structured_chain")
    def create_structured_chain(self):
        """Create structured answer generation chain with citations"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant. Answer questions based on the provided sources.
            
            Sources:
            {sources}
            
            Instructions:
            1. Answer in Japanese unless asked in English
            2. Cite sources by number [1], [2], etc.
            3. Assess your confidence (0-1)
            4. Note if clarification is needed
            
            {format_instructions}"""),
            ("user", "{question}")
        ])
        
        # Add format instructions
        prompt = prompt.partial(format_instructions=self.parser.get_format_instructions())
        
        chain = prompt | self.llm | self.parser
        return chain
    
    @traceable(name="answer_chain.create_conversational_chain")
    def create_conversational_chain(self):
        """Create conversational chain with memory"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant with access to a knowledge base.
            Use the provided context to answer questions accurately.
            Maintain conversation continuity.
            
            Current Context:
            {context}"""),
            MessagesPlaceholder(variable_name="history"),
            ("user", "{question}")
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        return chain
    
    @traceable(name="answer_chain.format_sources")
    def format_sources(self, documents: List[Document]) -> str:
        """
        Format documents as numbered sources
        
        Args:
            documents: List of documents
        
        Returns:
            Formatted source string
        """
        sources = []
        for i, doc in enumerate(documents, 1):
            source_type = doc.metadata.get("source_type", "unknown")
            title = doc.metadata.get("title", f"Source {i}")
            content = doc.page_content
            
            # Truncate if too long
            if len(content) > 500:
                content = content[:500] + "..."
            
            sources.append(f"[{i}] ({source_type}) {title}\n{content}")
        
        return "\n\n".join(sources)

class ReflectionChain:
    """Chain for answer reflection and improvement"""
    
    def __init__(self, llm: AzureChatOpenAI):
        """
        Initialize reflection chain
        
        Args:
            llm: Language model
        """
        self.llm = llm
    
    @traceable(name="reflection_chain.create_chain")
    def create_chain(self):
        """Create reflection chain"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a quality reviewer. Analyze the answer and provide improvement suggestions.
            
            Evaluation Criteria:
            1. Accuracy: Does the answer match the sources?
            2. Completeness: Are all aspects addressed?
            3. Clarity: Is the answer clear and well-structured?
            4. Citations: Are sources properly cited?
            
            Provide specific, actionable feedback."""),
            ("user", """Question: {question}
            
            Answer: {answer}
            
            Sources Used: {sources}
            
            Provide your evaluation and suggestions:""")
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        return chain
    
    @traceable(name="reflection_chain.should_reflect")
    def should_reflect(self, answer: AnswerWithCitations) -> bool:
        """
        Determine if reflection is needed
        
        Args:
            answer: Generated answer
        
        Returns:
            Whether reflection is needed
        """
        # Reflect if confidence is low
        if answer.confidence < 0.7:
            return True
        
        # Reflect if no citations
        if not answer.citations:
            return True
        
        # Reflect if clarification needed
        if answer.needs_clarification:
            return True
        
        return False

class SummarizationChain:
    """Chain for summarizing long contexts"""
    
    def __init__(self, llm: AzureChatOpenAI):
        """
        Initialize summarization chain
        
        Args:
            llm: Language model
        """
        self.llm = llm
    
    @traceable(name="summarization_chain.create_chain")
    def create_chain(self):
        """Create summarization chain"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Summarize the following documents to extract key information relevant to the question.
            Focus on facts, procedures, and specific details.
            Maintain important technical terms and numbers."""),
            ("user", """Question: {question}
            
            Documents:
            {documents}
            
            Summary:""")
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        return chain
    
    @traceable(name="summarization_chain.summarize_if_needed")
    def summarize_if_needed(self, documents: List[Document], threshold: int = 3000) -> str:
        """
        Summarize documents if total length exceeds threshold
        
        Args:
            documents: List of documents
            threshold: Character threshold
        
        Returns:
            Original or summarized content
        """
        total_length = sum(len(doc.page_content) for doc in documents)
        
        if total_length <= threshold:
            # No summarization needed
            return "\n\n".join([doc.page_content for doc in documents])
        
        # Summarize
        chain = self.create_chain()
        summary = chain.invoke({
            "question": "Provide key information",
            "documents": "\n\n".join([doc.page_content for doc in documents])
        })
        
        return summary