"""
Script to build vector index from crawled website content.

Usage:
    python scripts/build_index.py --url https://example.com --max-pages 100
"""

import argparse
import json
import logging
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from crawler import WebCrawler
from text_processor import TextProcessor
from embeddings import EmbeddingGenerator
from vector_store import VectorStore
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function to build vector index."""
    parser = argparse.ArgumentParser(description="Build vector index from website crawl")
    parser.add_argument("--url", type=str, required=True, help="Target website URL")
    parser.add_argument("--max-pages", type=int, default=50, help="Maximum pages to crawl")
    parser.add_argument("--depth", type=int, default=3, help="Maximum crawl depth")
    parser.add_argument("--output", type=str, default="./data/crawled_data.json", help="Output path for crawled data")
    parser.add_argument("--vector-db-path", type=str, default=None, help="Vector database save path")
    
    args = parser.parse_args()
    
    # Get configuration from environment or args
    vector_db_path = args.vector_db_path or os.getenv("VECTOR_DB_PATH", "./vector_store")
    chunk_size = int(os.getenv("CHUNK_SIZE", 500))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 100))
    embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    
    logger.info("=" * 80)
    logger.info("RAG Vector Index Builder")
    logger.info("=" * 80)
    logger.info(f"Target URL: {args.url}")
    logger.info(f"Max pages: {args.max_pages}")
    logger.info(f"Crawl depth: {args.depth}")
    logger.info(f"Chunk size: {chunk_size}")
    logger.info(f"Chunk overlap: {chunk_overlap}")
    logger.info(f"Embedding model: {embedding_model}")
    logger.info(f"Vector DB path: {vector_db_path}")
    logger.info("=" * 80)
    
    # Step 1: Crawl website
    logger.info("\n[STEP 1/5] Crawling website...")
    crawler = WebCrawler(
        base_url=args.url,
        max_pages=args.max_pages,
        max_depth=args.depth
    )
    pages = crawler.crawl()
    
    if not pages:
        logger.error("No pages were crawled. Exiting.")
        return
    
    logger.info(f"✓ Crawled {len(pages)} pages")
    
    # Save crawled data
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    crawler.save_to_json(args.output)
    logger.info(f"✓ Saved crawled data to {args.output}")
    
    # Step 2: Process text into chunks
    logger.info("\n[STEP 2/5] Processing and chunking text...")
    processor = TextProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    # Convert pages to dict format
    pages_dict = [
        {
            'url': page.url,
            'title': page.title,
            'content': page.content
        }
        for page in pages
    ]
    
    chunks = processor.process_pages(pages_dict)
    
    if not chunks:
        logger.error("No chunks were created. Exiting.")
        return
    
    logger.info(f"✓ Created {len(chunks)} text chunks")
    
    # Step 3: Generate embeddings
    logger.info("\n[STEP 3/5] Generating embeddings...")
    embedder = EmbeddingGenerator(model_name=embedding_model)
    
    # Extract text from chunks
    chunk_texts = [chunk.text for chunk in chunks]
    
    # Generate embeddings
    embeddings = embedder.generate_batch(chunk_texts)
    logger.info(f"✓ Generated {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")
    
    # Step 4: Create vector store
    logger.info("\n[STEP 4/5] Building vector store...")
    vector_store = VectorStore(embedding_dim=embeddings.shape[1])
    
    # Prepare metadata
    metadata = [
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
    
    # Add to vector store
    vector_store.add_embeddings(embeddings, metadata)
    logger.info(f"✓ Added {len(embeddings)} vectors to store")
    
    # Step 5: Save vector store
    logger.info("\n[STEP 5/5] Saving vector store...")
    vector_store.save(vector_db_path)
    logger.info(f"✓ Saved vector store to {vector_db_path}")
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("BUILD COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Pages crawled: {len(pages)}")
    logger.info(f"Chunks created: {len(chunks)}")
    logger.info(f"Embeddings generated: {len(embeddings)}")
    logger.info(f"Vector store saved to: {vector_db_path}")
    logger.info("\nYou can now start the API server:")
    logger.info("  python main.py")
    logger.info("\nOr test with:")
    logger.info('  curl -X POST "http://localhost:8000/api/v1/ask" \\')
    logger.info('    -H "Content-Type: application/json" \\')
    logger.info('    -d \'{"question": "Your question here"}\'')
    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nBuild interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Build failed: {e}", exc_info=True)
        sys.exit(1)