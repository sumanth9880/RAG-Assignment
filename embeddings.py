"""
Embedding generation module using Sentence Transformers.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
import logging

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generate embeddings for text using Sentence Transformers.
    
    Supports various pre-trained models for semantic similarity.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the Sentence Transformer model
            batch_size: Batch size for embedding generation
        """
        self.model_name = model_name
        self.batch_size = batch_size
        
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def generate(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as numpy array
        """
        embedding = self.model.encode([text], convert_to_numpy=True, show_progress_bar=False)
        return embedding[0]
    
    def generate_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: List of input texts
            
        Returns:
            Numpy array of shape (n_texts, embedding_dim)
        """
        logger.info(f"Generating embeddings for {len(texts)} texts")
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=True
        )
        
        logger.info(f"Generated embeddings with shape {embeddings.shape}")
        return embeddings


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    generator = EmbeddingGenerator()
    
    # Test single embedding
    text = "Python is a programming language"
    embedding = generator.generate(text)
    print(f"Single embedding shape: {embedding.shape}")
    
    # Test batch embeddings
    texts = [
        "Python is a programming language",
        "Machine learning is a subset of AI",
        "Natural language processing is fascinating"
    ]
    embeddings = generator.generate_batch(texts)
    print(f"Batch embeddings shape: {embeddings.shape}")