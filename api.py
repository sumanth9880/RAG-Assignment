"""
FastAPI Application for RAG Q&A System

Provides REST API endpoints for asking questions and getting answers
based on retrieved context from the vector database.
"""

import os
import time
import logging
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from vector_store import VectorStore
from generator import AnswerGenerator
from embeddings import EmbeddingGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="RAG Q&A Support Bot API",
    description="Retrieval Augmented Generation API for question answering",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class QuestionRequest(BaseModel):
    """Request model for asking a question."""
    question: str = Field(..., description="The question to ask", min_length=1)
    top_k: int = Field(5, description="Number of context chunks to retrieve", ge=1, le=20)


class SourceInfo(BaseModel):
    """Information about a source document."""
    url: str
    relevance_score: float
    chunk: str
    title: str


class QuestionResponse(BaseModel):
    """Response model for a question."""
    answer: str
    sources: List[SourceInfo]
    metadata: dict


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    vector_db_loaded: bool
    num_documents: int
    timestamp: str


# Global instances (initialized on startup)
vector_store: Optional[VectorStore] = None
answer_generator: Optional[AnswerGenerator] = None
embedding_generator: Optional[EmbeddingGenerator] = None


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    global vector_store, answer_generator, embedding_generator
    
    try:
        logger.info("Initializing RAG system components...")
        
        # Load environment variables
        from dotenv import load_dotenv
        load_dotenv()
        
        # Initialize embedding generator
        embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        embedding_generator = EmbeddingGenerator(model_name=embedding_model)
        logger.info(f"Embedding generator initialized with model: {embedding_model}")
        
        # Initialize vector store WITH embedding_generator
        vector_store = VectorStore(
            embedding_dim=384,
            embedding_generator=embedding_generator
        )
        
        # Try to load existing index
        index_path = os.getenv("INDEX_PATH", "faiss_index")
        if os.path.exists(f"{index_path}.index"):
            vector_store.load(index_path)
            logger.info(f"Loaded vector store from {index_path}")
        else:
            logger.warning(f"No existing index found at {index_path}")
            logger.warning("Please run build_index.py first to create the index")
        
        # Initialize answer generator
        llm_model = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
        answer_generator = AnswerGenerator(model=llm_model)
        logger.info(f"Answer generator initialized with model: {llm_model}")
        
        logger.info("✅ RAG system initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "RAG Q&A Support Bot API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health"
    }


@app.get("/api/v1/health", response_model=HealthResponse)
async def health_check():
    """
    Check the health status of the system.
    """
    try:
        num_docs = len(vector_store.metadata) if vector_store and vector_store.metadata else 0
        vector_db_loaded = vector_store is not None and vector_store.index is not None
        
        return HealthResponse(
            status="healthy" if vector_db_loaded else "unhealthy",
            vector_db_loaded=vector_db_loaded,
            num_documents=num_docs,
            timestamp=datetime.utcnow().isoformat() + "Z"
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question and get an answer with sources.
    """
    try:
        start_time = time.time()
        
        logger.info(f"Received question: {request.question}")
        
        # Check if vector store is loaded
        if not vector_store or not vector_store.index:
            raise HTTPException(
                status_code=503,
                detail="Vector database not loaded. Please run build_index.py first."
            )
        
        logger.info(f"Vector store has {vector_store.num_vectors} vectors")
        
        # Search for relevant chunks
        logger.info("Calling vector_store.search()...")
        results = vector_store.search(
            query=request.question,
            top_k=request.top_k
        )
        
        logger.info(f"Search returned {len(results) if results else 0} results")
        logger.info(f"Results type: {type(results)}")
        if results:
            logger.info(f"First result type: {type(results[0])}")
            logger.info(f"First result: {results[0]}")
        
        if not results:
            return QuestionResponse(
                answer="I couldn't find relevant information to answer your question.",
                sources=[],
                metadata={
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "num_sources_used": 0,
                    "model": answer_generator.model
                }
            )
        
        # Results are already in correct format from vector_store.search()
        # No need to reformat - use directly
        contexts = results
        
        logger.info(f"Prepared {len(contexts)} contexts")
        
        # Generate answer using LLM
        logger.info("Calling answer_generator.generate()...")
        answer = answer_generator.generate(
            question=request.question,
            context_chunks=contexts
        )
        
        logger.info("Answer generated successfully")
        
        # Format sources for response
        sources = []
        for i, ctx in enumerate(contexts[:request.top_k], 1):
            sources.append(
                SourceInfo(
                    url=ctx.get('url', 'Unknown'),
                    relevance_score=ctx.get('score', 0.0),
                    chunk=ctx.get('text', '')[:200] + "...",
                    title=ctx.get('title', 'Unknown')
                )
            )
        
        processing_time = int((time.time() - start_time) * 1000)
        
        logger.info(f"Question answered in {processing_time}ms")
        
        return QuestionResponse(
            answer=answer,
            sources=sources,
            metadata={
                "processing_time_ms": processing_time,
                "num_sources_used": len(sources),
                "model": answer_generator.model
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        logger.error(f"Error processing question: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))
