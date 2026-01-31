"""
Test suite for RAG Q&A Support Bot components.
"""

import pytest
import numpy as np
from embeddings import EmbeddingGenerator
from vector_store import VectorStore
from text_processor import TextProcessor


class TestEmbeddingGenerator:
    """Tests for EmbeddingGenerator."""
    
    def test_initialization(self):
        """Test embedding generator initialization."""
        generator = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
        assert generator.model is not None
        assert generator.embedding_dim == 384
    
    def test_single_embedding(self):
        """Test single text embedding generation."""
        generator = EmbeddingGenerator()
        text = "This is a test sentence"
        embedding = generator.generate(text)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)
    
    def test_batch_embeddings(self):
        """Test batch embedding generation."""
        generator = EmbeddingGenerator()
        texts = ["First sentence", "Second sentence", "Third sentence"]
        embeddings = generator.generate_batch(texts)
        
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (3, 384)


class TestVectorStore:
    """Tests for VectorStore."""
    
    def test_initialization(self):
        """Test vector store initialization."""
        store = VectorStore(embedding_dim=384)
        assert store.embedding_dim == 384
        assert store.num_vectors == 0
    
    def test_add_embeddings(self):
        """Test adding embeddings to store."""
        store = VectorStore(embedding_dim=384)
        embeddings = np.random.randn(10, 384).astype('float32')
        metadata = [{'id': i, 'text': f'Document {i}'} for i in range(10)]
        
        store.add_embeddings(embeddings, metadata)
        assert store.num_vectors == 10
    
    def test_search(self):
        """Test similarity search."""
        store = VectorStore(embedding_dim=384)
        
        # Add some embeddings
        embeddings = np.random.randn(100, 384).astype('float32')
        metadata = [{'id': i, 'text': f'Document {i}'} for i in range(100)]
        store.add_embeddings(embeddings, metadata)
        
        # Search
        query = np.random.randn(384).astype('float32')
        results = store.search(query, top_k=5)
        
        assert len(results) == 5
        assert all(isinstance(r[0], dict) for r in results)
        assert all(isinstance(r[1], float) for r in results)
    
    def test_save_and_load(self, tmp_path):
        """Test saving and loading vector store."""
        # Create and populate store
        store = VectorStore(embedding_dim=384)
        embeddings = np.random.randn(50, 384).astype('float32')
        metadata = [{'id': i} for i in range(50)]
        store.add_embeddings(embeddings, metadata)
        
        # Save
        save_path = str(tmp_path / "test_store")
        store.save(save_path)
        
        # Load
        loaded_store = VectorStore.load(save_path)
        
        assert loaded_store.num_vectors == 50
        assert loaded_store.embedding_dim == 384


class TestTextProcessor:
    """Tests for TextProcessor."""
    
    def test_initialization(self):
        """Test text processor initialization."""
        processor = TextProcessor(chunk_size=500, chunk_overlap=100)
        assert processor.chunk_size == 500
        assert processor.chunk_overlap == 100
    
    def test_clean_text(self):
        """Test text cleaning."""
        processor = TextProcessor()
        dirty_text = "This  is   a    test\n\n\n\n\nwith    extra   whitespace"
        clean_text = processor.clean_text(dirty_text)
        
        assert "  " not in clean_text
        assert clean_text.count('\n\n') <= 1
    
    def test_chunk_text(self):
        """Test text chunking."""
        processor = TextProcessor(chunk_size=100, chunk_overlap=20)
        text = "A" * 300  # 300 characters
        
        chunks = processor.chunk_text(
            text=text,
            source_url="http://example.com",
            source_title="Test"
        )
        
        assert len(chunks) > 1
        assert all(chunk.source_url == "http://example.com" for chunk in chunks)
    
    def test_process_pages(self):
        """Test processing multiple pages."""
        processor = TextProcessor(chunk_size=200, chunk_overlap=50)
        
        pages = [
            {
                'url': 'http://example.com/page1',
                'title': 'Page 1',
                'content': 'A' * 400
            },
            {
                'url': 'http://example.com/page2',
                'title': 'Page 2',
                'content': 'B' * 400
            }
        ]
        
        chunks = processor.process_pages(pages)
        
        assert len(chunks) > 2
        assert any('A' in chunk.text for chunk in chunks)
        assert any('B' in chunk.text for chunk in chunks)


@pytest.mark.asyncio
class TestAPI:
    """Tests for FastAPI endpoints."""
    
    async def test_root_endpoint(self):
        """Test root endpoint."""
        from httpx import AsyncClient
        from api import app
        
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get("/")
            assert response.status_code == 200
            assert "message" in response.json()
    
    async def test_health_endpoint(self):
        """Test health check endpoint."""
        from httpx import AsyncClient
        from api import app
        
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get("/api/v1/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert "vector_db_loaded" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
