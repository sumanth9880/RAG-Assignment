# RAG Q&A Support Bot

A production-ready Retrieval Augmented Generation (RAG) system that crawls website content, generates embeddings, stores them in a vector database, and provides accurate answers to user questions based solely on the crawled content.

## 🎯 Project Overview

This project implements a complete RAG pipeline that:
- **Crawls** website pages and extracts clean text content
- **Chunks** text into semantically meaningful segments
- **Generates** embeddings using state-of-the-art models
- **Stores** vectors in FAISS vector database for efficient retrieval
- **Retrieves** relevant context based on semantic similarity
- **Generates** accurate answers grounded in crawled content only

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Website   │────▶│   Crawler    │────▶│   Cleaner   │
└─────────────┘     └──────────────┘     └─────────────┘
                                                 │
                                                 ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│    API      │◀────│Vector Database│◀────│  Embeddings │
│  Endpoint   │     │    (FAISS)    │     │  Generator  │
└─────────────┘     └──────────────┘     └─────────────┘
```

## 🚀 Features

### Core RAG Pipeline
- ✅ **Website Crawling**: BeautifulSoup-based crawler with configurable depth
- ✅ **Text Cleaning**: Remove HTML tags, scripts, styles, and normalize whitespace
- ✅ **Smart Chunking**: Semantic text chunking with overlap for context preservation
- ✅ **Embeddings**: Sentence-Transformers for high-quality vector representations
- ✅ **Vector Storage**: FAISS for efficient similarity search
- ✅ **Context Retrieval**: Top-K semantic search with relevance scoring
- ✅ **Answer Generation**: OpenAI GPT-4 or compatible models with grounded responses

### API Features
- ✅ FastAPI REST endpoint for Q&A
- ✅ Request validation with Pydantic models
- ✅ Error handling and logging
- ✅ CORS support for frontend integration
- ✅ Health check endpoint
- ✅ Swagger/OpenAPI documentation

### Quality Features
- ✅ Source attribution in answers
- ✅ Relevance threshold filtering
- ✅ Hallucination prevention (answers only from crawled content)
- ✅ Comprehensive logging
- ✅ Configuration management via environment variables

## 📋 Prerequisites

- Python 3.9+
- OpenAI API key (or compatible LLM API)
- 4GB+ RAM recommended for embedding models

## 🛠️ Installation

### 1. Clone Repository
```bash
git clone <your-repo-url>
cd rag-qa-support-bot
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment
Create a `.env` file in the project root:
```env
# Required
OPENAI_API_KEY=your_openai_api_key_here

# Optional - Customize as needed
TARGET_URL=https://docs.python.org/3/
MAX_PAGES=50
CHUNK_SIZE=500
CHUNK_OVERLAP=100
TOP_K_RESULTS=5
EMBEDDING_MODEL=all-MiniLM-L6-v2
VECTOR_DB_PATH=./vector_store
```

## 📊 Project Structure

```
rag-qa-support-bot/
├── src/
│   ├── __init__.py
│   ├── crawler.py           # Website crawling logic
│   ├── text_processor.py    # Text cleaning and chunking
│   ├── embeddings.py        # Embedding generation
│   ├── vector_store.py      # FAISS vector database operations
│   ├── retriever.py         # Context retrieval logic
│   ├── generator.py         # Answer generation with LLM
│   └── api.py              # FastAPI application
├── tests/
│   ├── __init__.py
│   ├── test_crawler.py
│   ├── test_text_processor.py
│   └── test_api.py
├── scripts/
│   ├── build_index.py      # Script to crawl and build vector index
│   └── test_api.sh         # API testing script
├── data/
│   └── crawled_data.json   # Cached crawled content
├── vector_store/
│   └── faiss.index         # FAISS vector index
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── main.py                 # Entry point
```

## 🔧 Usage

### Step 1: Build Vector Index

Crawl website and create vector database:
```bash
python scripts/build_index.py --url https://example.com --max-pages 100
```

Options:
- `--url`: Target website URL (required)
- `--max-pages`: Maximum pages to crawl (default: 50)
- `--depth`: Crawl depth limit (default: 3)
- `--output`: Output path for crawled data (default: ./data/crawled_data.json)

### Step 2: Start API Server

```bash
python main.py
```

Or with uvicorn directly:
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at: `http://localhost:8000`

### Step 3: Test the API

#### Using cURL
```bash
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'
```

#### Using Postman
1. Create new POST request to `http://localhost:8000/api/v1/ask`
2. Set Content-Type: `application/json`
3. Body (raw JSON):
```json
{
  "question": "What is Python?",
  "top_k": 5
}
```

#### Using Python requests
```python
import requests

response = requests.post(
    "http://localhost:8000/api/v1/ask",
    json={"question": "What is Python?", "top_k": 5}
)
print(response.json())
```

### Step 4: View API Documentation

Interactive Swagger UI: `http://localhost:8000/docs`
ReDoc documentation: `http://localhost:8000/redoc`

## 📡 API Endpoints

### POST /api/v1/ask
Ask a question and get an answer based on crawled content.

**Request:**
```json
{
  "question": "What is the main feature of Python?",
  "top_k": 5
}
```

**Response:**
```json
{
  "answer": "Python is a high-level, interpreted programming language known for its simplicity and readability...",
  "sources": [
    {
      "url": "https://example.com/about-python",
      "relevance_score": 0.87,
      "chunk": "Python is a programming language that lets you work quickly..."
    }
  ],
  "metadata": {
    "processing_time_ms": 245,
    "num_sources_used": 3,
    "model": "gpt-4"
  }
}
```

### GET /api/v1/health
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "vector_db_loaded": true,
  "num_documents": 150,
  "timestamp": "2026-01-31T10:21:00Z"
}
```

## 🧪 Testing

### Run Unit Tests
```bash
pytest tests/ -v
```

### Run with Coverage
```bash
pytest tests/ --cov=src --cov-report=html
```

### Test Individual Components

**Test Crawler:**
```bash
python -m src.crawler --url https://example.com --max-pages 5
```

**Test Embeddings:**
```bash
python -c "from src.embeddings import EmbeddingGenerator; eg = EmbeddingGenerator(); print(eg.generate('test text').shape)"
```

**Test Vector Store:**
```bash
python -c "from src.vector_store import VectorStore; vs = VectorStore(); print('Vector store initialized')"
```

## 🔍 How It Works

### 1. Crawling Phase
```python
# Crawler visits website and extracts content
crawler = WebCrawler(base_url="https://example.com", max_pages=50)
pages = crawler.crawl()
# Output: List of {url, content, metadata}
```

### 2. Text Processing Phase
```python
# Clean HTML and chunk into segments
processor = TextProcessor(chunk_size=500, overlap=100)
chunks = processor.process(pages)
# Output: List of text chunks with metadata
```

### 3. Embedding Phase
```python
# Generate vector embeddings for each chunk
embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
embeddings = embedder.generate_batch(chunks)
# Output: NumPy array of shape (n_chunks, embedding_dim)
```

### 4. Indexing Phase
```python
# Store embeddings in FAISS vector database
vector_store = VectorStore()
vector_store.add_embeddings(embeddings, metadata=chunks)
vector_store.save("./vector_store/faiss.index")
# Output: FAISS index saved to disk
```

### 5. Retrieval Phase
```python
# Query vector database for relevant context
retriever = ContextRetriever(vector_store, embedder)
contexts = retriever.retrieve(query="What is Python?", top_k=5)
# Output: Top 5 most relevant chunks with scores
```

### 6. Generation Phase
```python
# Generate answer using LLM with retrieved context
generator = AnswerGenerator(model="gpt-4")
answer = generator.generate(query="What is Python?", contexts=contexts)
# Output: Grounded answer with source attribution
```

## ⚙️ Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `TARGET_URL` | Default crawl target | https://docs.python.org/3/ |
| `MAX_PAGES` | Max pages to crawl | 50 |
| `CRAWL_DEPTH` | Max crawl depth | 3 |
| `CHUNK_SIZE` | Text chunk size (chars) | 500 |
| `CHUNK_OVERLAP` | Chunk overlap (chars) | 100 |
| `TOP_K_RESULTS` | Number of results to retrieve | 5 |
| `EMBEDDING_MODEL` | Sentence transformer model | all-MiniLM-L6-v2 |
| `VECTOR_DB_PATH` | Vector store save path | ./vector_store |
| `LLM_MODEL` | OpenAI model name | gpt-4 |
| `LLM_TEMPERATURE` | Generation temperature | 0.3 |
| `MAX_TOKENS` | Max tokens in response | 500 |

### Embedding Models

Available Sentence-Transformers models:
- `all-MiniLM-L6-v2` (default) - Fast, 384 dimensions
- `all-mpnet-base-v2` - Higher quality, 768 dimensions
- `paraphrase-multilingual-MiniLM-L12-v2` - Multilingual support

### LLM Models

Supported OpenAI models:
- `gpt-4` (recommended) - Best quality
- `gpt-4-turbo` - Faster with good quality
- `gpt-3.5-turbo` - Budget-friendly option

## 🎯 Best Practices

### Crawling
1. **Respect robots.txt**: Check website's crawling policies
2. **Rate limiting**: Add delays between requests to avoid overloading servers
3. **User-Agent**: Set proper User-Agent header
4. **Error handling**: Handle timeouts, 404s, and connection errors gracefully

### Text Processing
1. **Chunk size**: 500-1000 chars works well for most content
2. **Overlap**: 10-20% overlap preserves context across chunks
3. **Cleaning**: Remove navigation, footers, and boilerplate content
4. **Normalization**: Consistent whitespace and encoding

### Embeddings
1. **Model selection**: Balance between quality and speed
2. **Batch processing**: Process multiple chunks together for efficiency
3. **Caching**: Cache embeddings to avoid regenerating

### Retrieval
1. **Top-K**: Retrieve 3-5 most relevant chunks
2. **Relevance threshold**: Filter out low-relevance results (score < 0.5)
3. **Diversity**: Consider maximal marginal relevance for diverse results

### Generation
1. **Temperature**: Use low temperature (0.2-0.4) for factual answers
2. **Context window**: Don't exceed model's context limit
3. **Prompt engineering**: Clear instructions to stay grounded in provided context
4. **Source citation**: Always include source URLs in responses

## 🐛 Troubleshooting

### Issue: "No relevant context found"
**Solution**: Lower the relevance threshold or increase top_k value

### Issue: "Vector database not found"
**Solution**: Run `python scripts/build_index.py` to create the index first

### Issue: "OpenAI API rate limit exceeded"
**Solution**: Add exponential backoff retry logic or reduce request frequency

### Issue: "Out of memory during embedding generation"
**Solution**: Reduce batch size or use a smaller embedding model

### Issue: "Crawler getting blocked"
**Solution**: Add User-Agent header, implement delays, or use proxy rotation

## 📈 Performance Optimization

1. **Parallel crawling**: Use asyncio for concurrent page downloads
2. **Batch embedding**: Process chunks in batches (32-64 at a time)
3. **FAISS GPU**: Use GPU-accelerated FAISS for large-scale search
4. **Caching**: Cache embeddings and frequently accessed results
5. **Index optimization**: Use IVF or HNSW indices for millions of vectors

## 🔐 Security Considerations

1. **API authentication**: Add JWT or API key authentication
2. **Rate limiting**: Implement request rate limiting
3. **Input validation**: Sanitize user inputs
4. **Secret management**: Use environment variables, never commit secrets
5. **HTTPS**: Use HTTPS in production

## 📝 Submission Checklist

- [x] All crawling, chunking, embedding, and retrieval steps implemented
- [x] FAISS vector database integration
- [x] FastAPI endpoint for Q&A
- [x] Clear and comprehensive README
- [x] Requirements.txt with all dependencies
- [x] Test scripts for API validation
- [x] Example usage with cURL and Postman
- [x] Error handling throughout pipeline
- [x] Logging for debugging
- [x] Configuration via environment variables
- [x] Code pushed to main branch
- [x] PR created to feedback branch

## 🚀 Future Enhancements

- [ ] Add Pinecone or Weaviate as alternative vector stores
- [ ] Implement hybrid search (keyword + semantic)
- [ ] Add conversation memory for multi-turn Q&A
- [ ] Support for PDF and document crawling
- [ ] Add monitoring and analytics dashboard
- [ ] Implement A/B testing for different retrieval strategies
- [ ] Add multilingual support
- [ ] Create web UI for easier interaction

## 📚 References

- [Retrieval Augmented Generation Paper](https://arxiv.org/abs/2005.11401)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Sentence-Transformers](https://www.sbert.net/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)

## 📧 Contact

For questions or issues, please create an issue in the repository.

## 📄 License

MIT License - See LICENSE file for details

---

**Built with ❤️ for learning RAG systems**


**Every thing is under review**