"""
Text processing module for cleaning and chunking text content.
"""

import re
from typing import List, Dict
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    text: str
    chunk_id: int
    source_url: str
    source_title: str
    start_char: int
    end_char: int


class TextProcessor:
    """
    Text processor for cleaning and chunking crawled content.
    
    Features:
    - HTML entity decoding
    - Whitespace normalization
    - Semantic chunking with overlap
    - Metadata preservation
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        min_chunk_size: int = 50
    ):
        """
        Initialize the text processor.
        
        Args:
            chunk_size: Target size for text chunks (in characters)
            chunk_overlap: Number of overlapping characters between chunks
            min_chunk_size: Minimum chunk size (discard smaller chunks)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        
        logger.info(f"Initialized TextProcessor (chunk_size={chunk_size}, overlap={chunk_overlap})")
    
    def clean_text(self, text: str) -> str:
        """
        Clean text content.
        
        Args:
            text: Raw text content
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove multiple newlines
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:()\-\'"]+', '', text)
        
        # Normalize whitespace around punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        
        return text.strip()
    
    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        # Simple sentence splitting (can be improved with NLTK)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk_text(
        self,
        text: str,
        source_url: str = "",
        source_title: str = ""
    ) -> List[TextChunk]:
        """
        Chunk text into overlapping segments.
        
        Args:
            text: Text to chunk
            source_url: URL of source document
            source_title: Title of source document
            
        Returns:
            List of TextChunk objects
        """
        chunks = []
        chunk_id = 0
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # Try to break at sentence boundary if possible
            if end < len(text):
                # Look for sentence ending within a window
                window_start = max(start, end - 50)
                window_end = min(len(text), end + 50)
                window = text[window_start:window_end]
                
                # Find last sentence ending in window
                match = None
                for pattern in [r'[.!?]\s', r'\n\n', r'[.!?]$']:
                    matches = list(re.finditer(pattern, window))
                    if matches:
                        match = matches[-1]
                        break
                
                if match:
                    # Adjust end to sentence boundary
                    end = window_start + match.end()
            
            # Extract chunk
            chunk_text = text[start:end].strip()
            
            # Only add if meets minimum size
            if len(chunk_text) >= self.min_chunk_size:
                chunk = TextChunk(
                    text=chunk_text,
                    chunk_id=chunk_id,
                    source_url=source_url,
                    source_title=source_title,
                    start_char=start,
                    end_char=end
                )
                chunks.append(chunk)
                chunk_id += 1
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        logger.debug(f"Created {len(chunks)} chunks from text of length {len(text)}")
        return chunks
    
    def process_pages(self, pages: List[Dict]) -> List[TextChunk]:
        """
        Process multiple pages into chunks.
        
        Args:
            pages: List of crawled page dictionaries with 'url', 'title', 'content'
            
        Returns:
            List of all text chunks
        """
        all_chunks = []
        
        for page in pages:
            url = page.get('url', '')
            title = page.get('title', '')
            content = page.get('content', '')
            
            if not content:
                logger.warning(f"Skipping page with no content: {url}")
                continue
            
            # Clean the content
            cleaned_content = self.clean_text(content)
            
            # Chunk the content
            chunks = self.chunk_text(
                text=cleaned_content,
                source_url=url,
                source_title=title
            )
            
            all_chunks.extend(chunks)
        
        logger.info(f"Processed {len(pages)} pages into {len(all_chunks)} chunks")
        return all_chunks
    
    def chunks_to_dict(self, chunks: List[TextChunk]) -> List[Dict]:
        """
        Convert TextChunk objects to dictionaries for serialization.
        
        Args:
            chunks: List of TextChunk objects
            
        Returns:
            List of dictionaries
        """
        return [
            {
                'text': chunk.text,
                'chunk_id': chunk.chunk_id,
                'source_url': chunk.source_url,
                'source_title': chunk.source_title,
                'start_char': chunk.start_char,
                'end_char': chunk.end_char
            }
            for chunk in chunks
        ]


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    processor = TextProcessor(chunk_size=200, chunk_overlap=50)
    
    sample_text = """
    Python is a high-level, interpreted programming language. It was created by 
    Guido van Rossum and first released in 1991. Python's design philosophy emphasizes 
    code readability with the use of significant indentation. Its language constructs 
    and object-oriented approach aim to help programmers write clear, logical code for 
    small and large-scale projects.
    """
    
    chunks = processor.chunk_text(
        text=sample_text,
        source_url="https://example.com/python",
        source_title="About Python"
    )
    
    print(f"Created {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i}:")
        print(f"  Text: {chunk.text[:100]}...")
        print(f"  Chars: {chunk.start_char}-{chunk.end_char}")