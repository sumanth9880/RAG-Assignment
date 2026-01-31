"""
Vector store module using FAISS for efficient similarity search.
"""

import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class VectorStore:
    """
    FAISS-based vector store for efficient similarity search.
    
    Features:
    - Fast similarity search using FAISS
    - Metadata storage alongside vectors
    - Save/load functionality
    - Top-K retrieval with scores
    - Integrated embedding generation for queries
    """
    
    def __init__(self, embedding_dim: int = 384, embedding_generator=None):
        """
        Initialize the vector store.
        
        Args:
            embedding_dim: Dimension of embedding vectors
            embedding_generator: Optional EmbeddingGenerator instance for query encoding
        """
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.metadata: List[Dict] = []
        self.embedding_generator = embedding_generator
        
        logger.info(f"Initialized FAISS vector store with dimension {embedding_dim}")
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict]):
        """
        Add embeddings and their metadata to the store.
        
        Args:
            embeddings: Numpy array of shape (n, embedding_dim)
            metadata: List of metadata dictionaries for each embedding
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        # Ensure correct dtype and shape
        embeddings = embeddings.astype('float32')
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store metadata
        self.metadata.extend(metadata)
        
        logger.info(f"Added {len(embeddings)} embeddings. Total: {self.index.ntotal}")
    
    def search(self, query: Union[str, np.ndarray], top_k: int = 5) -> List[Dict]:
        """
        Search for similar vectors.
        
        Args:
            query: Either a text query (str) or query embedding vector (np.ndarray)
            top_k: Number of top results to return
            
        Returns:
            List of result dictionaries with metadata and scores
        """
        try:
            # Convert text query to embedding if needed
            if isinstance(query, str):
                if self.embedding_generator is None:
                    raise ValueError("EmbeddingGenerator not provided. Cannot encode text queries.")
                
                logger.info(f"Generating embedding for query: {query[:50]}...")
                
                # Generate embedding from text using generate() for single text
                query_embedding = self.embedding_generator.generate(query)
                
                logger.info(f"Generated embedding with shape: {query_embedding.shape}")
            else:
                query_embedding = query
            
            # Ensure correct shape and dtype
            if not isinstance(query_embedding, np.ndarray):
                query_embedding = np.array(query_embedding)
            
            query_embedding = query_embedding.astype('float32').reshape(1, -1)
            
            # Check if index has vectors
            if self.index.ntotal == 0:
                logger.warning("Vector store is empty. No results to return.")
                return []
            
            # Search FAISS index
            k = min(top_k, self.index.ntotal)
            logger.info(f"Searching for top {k} results...")
            distances, indices = self.index.search(query_embedding, k)
            
            # Retrieve metadata for results
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx < len(self.metadata) and idx != -1:
                    # Convert L2 distance to similarity score (inverse)
                    similarity_score = 1 / (1 + float(dist))
                    
                    # Create result dictionary
                    result = {
                        'text': self.metadata[idx].get('text', ''),
                        'url': self.metadata[idx].get('url', 'Unknown'),
                        'title': self.metadata[idx].get('title', 'Unknown'),
                        'score': similarity_score,
                        'distance': float(dist)
                    }
                    results.append(result)
            
            logger.info(f"Found {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error during search: {e}")
            raise

    def save(self, path: str):
        """
        Save vector store to disk.
        
        Args:
            path: Base path for saving files (without extension)
        """
        directory = os.path.dirname(path) if os.path.dirname(path) else '.'
        os.makedirs(directory, exist_ok=True)
        
        # Save FAISS index
        index_path = f"{path}.index"
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata_path = f"{path}.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'metadata': self.metadata,
                'embedding_dim': self.embedding_dim
            }, f)
        
        logger.info(f"Saved vector store to {path}")
    
    def load(self, path: str):
        """
        Load vector store from disk.
        
        Args:
            path: Base path for loading files (without extension)
        """
        # Load metadata
        metadata_path = f"{path}.pkl"
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
        
        # Update embedding dimension
        self.embedding_dim = data['embedding_dim']
        
        # Load FAISS index
        index_path = f"{path}.index"
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        self.metadata = data['metadata']
        
        logger.info(f"Loaded vector store from {path} with {self.index.ntotal} vectors")
    
    @classmethod
    def load_from_path(cls, path: str, embedding_generator=None) -> 'VectorStore':
        """
        Load vector store from disk (class method).
        
        Args:
            path: Base path for loading files (without extension)
            embedding_generator: Optional EmbeddingGenerator instance
            
        Returns:
            Loaded VectorStore instance
        """
        # Load metadata first to get embedding_dim
        metadata_path = f"{path}.pkl"
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
        
        # Create instance
        store = cls(embedding_dim=data['embedding_dim'], embedding_generator=embedding_generator)
        
        # Load FAISS index
        index_path = f"{path}.index"
        store.index = faiss.read_index(index_path)
        
        # Load metadata
        store.metadata = data['metadata']
        
        logger.info(f"Loaded vector store from {path} with {store.index.ntotal} vectors")
        return store
    
    @property
    def num_vectors(self) -> int:
        """Get number of vectors in store."""
        return self.index.ntotal


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example usage
    store = VectorStore(embedding_dim=384)
    
    # Add sample embeddings
    sample_embeddings = np.random.randn(100, 384).astype('float32')
    sample_metadata = [
        {
            'text': f'Document {i} content here',
            'url': f'https://example.com/doc{i}',
            'title': f'Document {i}'
        } 
        for i in range(100)
    ]
    
    store.add_embeddings(sample_embeddings, sample_metadata)
    
    # Search with embedding vector
    query = np.random.randn(384).astype('float32')
    results = store.search(query, top_k=5)
    
    print(f"Top 5 results:")
    for result in results:
        print(f"  - {result['title']}: {result['score']:.4f}")
    
    # Save and load
    store.save("./test_vector_store")
    
    # Load using instance method
    new_store = VectorStore(embedding_dim=384)
    new_store.load("./test_vector_store")
    print(f"Loaded store has {new_store.num_vectors} vectors")
