# RAG Q&A Support Bot - Project Submission

## 📋 Project Overview

This project implements a complete **Retrieval Augmented Generation (RAG)** system that:
1. Crawls website content
2. Processes and chunks text
3. Generates embeddings
4. Stores vectors in FAISS database
5. Retrieves relevant context
6. Generates accurate answers using OpenAI GPT

## ✅ Implementation Checklist

### Core RAG Pipeline Components

- ✅ **Web Crawler** (`crawler.py`)
  - Breadth-first crawling with depth limit
  - URL filtering and normalization
  - HTML content extraction
  - Rate limiting and error handling

- ✅ **Text Processor** (`text_processor.py`)
  - HTML cleaning and text normalization
  - Semantic chunking with overlap
  - Metadata preservation

- ✅ **Embedding Generator** (`embeddings.py`)
  - Sentence-Transformers integration
  - Batch processing support
  - Multiple model options

- ✅ **Vector Store** (`vector_store.py`)
  - FAISS index implementation
  - Metadata storage
  - Similarity search
  - Save/load functionality

- ✅ **Answer Generator** (`generator.py`)
  - OpenAI GPT integration
  - Context-grounded responses
  - Hallucination prevention

- ✅ **API Endpoint** (`api.py`)
  - FastAPI REST API
  - Request validation
  - Error handling
  - Health check endpoint

### Additional Features

- ✅ **Build Script** (`build_index.py`)
  - CLI for building vector index
  - Progress tracking
  - Configurable parameters

- ✅ **Main Entry Point** (`main.py`)
  - API server launcher

- ✅ **Configuration** (`.env.example`)
  - Environment-based configuration
  - All parameters documented

- ✅ **Testing**
  - Unit tests (`test_rag.py`)
  - API test script (`test_api.sh`)
  - Comprehensive test coverage

- ✅ **Documentation**
  - Comprehensive README.md
  - Quick Start Guide (QUICKSTART.md)
  - Code comments and docstrings

## 📁 Project Structure

```
rag-qa-support-bot/
├── README.md                  # Main documentation
├── QUICKSTART.md             # Quick start guide
├── requirements.txt          # Python dependencies
├── .env.example             # Environment template
├── .gitignore               # Git ignore rules
├── main.py                  # API entry point
├── crawler.py               # Web crawling module
├── text_processor.py        # Text processing module
├── embeddings.py            # Embedding generation
├── vector_store.py          # FAISS vector database
├── generator.py             # Answer generation
├── api.py                   # FastAPI application
├── scripts/
│   ├── build_index.py      # Index building script
│   └── test_api.sh         # API testing script
└── test_rag.py             # Unit tests
```

## 🚀 How to Run

### 1. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Build Vector Index

```bash
python scripts/build_index.py --url https://docs.python.org/3/ --max-pages 50
```

### 4. Start API Server

```bash
python main.py
```

### 5. Test API

```bash
# Using cURL
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'

# Or use the test script
bash scripts/test_api.sh

# Or visit interactive docs
# http://localhost:8000/docs
```

## 🧪 Testing

### Run Unit Tests

```bash
pytest test_rag.py -v
```

### Test API Manually

1. **Health Check:**
```bash
curl http://localhost:8000/api/v1/health
```

2. **Ask Question:**
```bash
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main features?",
    "top_k": 5
  }'
```

### Using Postman

1. Import the API from: `http://localhost:8000/openapi.json`
2. Create POST request to `/api/v1/ask`
3. Set body as JSON:
```json
{
  "question": "Your question here",
  "top_k": 5
}
```

## 📊 Technical Implementation Details

### RAG Workflow

```
User Question
    ↓
[Embedding Generator] → Query Embedding
    ↓
[Vector Store] → Top-K Similar Chunks
    ↓
[Context + Query] → LLM Prompt
    ↓
[OpenAI GPT] → Grounded Answer
    ↓
API Response with Sources
```

### Technology Stack

- **Web Crawling:** BeautifulSoup4, Requests
- **Text Processing:** Python regex, custom chunking
- **Embeddings:** Sentence-Transformers (all-MiniLM-L6-v2)
- **Vector Database:** FAISS (Facebook AI Similarity Search)
- **LLM:** OpenAI GPT-4 / GPT-3.5-turbo
- **API Framework:** FastAPI
- **Testing:** Pytest

### Key Design Decisions

1. **FAISS over Pinecone:** Local deployment, no external dependencies
2. **Sentence-Transformers:** High-quality embeddings, open-source
3. **FastAPI:** Modern, async, automatic documentation
4. **Modular Design:** Each component is independent and testable
5. **Configuration via .env:** Easy deployment and customization

## 📝 API Documentation

### Endpoints

#### POST /api/v1/ask
Ask a question and get an answer.

**Request:**
```json
{
  "question": "What is Python?",
  "top_k": 5
}
```

**Response:**
```json
{
  "answer": "Python is a high-level, interpreted programming language...",
  "sources": [
    {
      "url": "https://docs.python.org/3/",
      "relevance_score": 0.87,
      "chunk": "Python is a programming language...",
      "title": "Python Documentation"
    }
  ],
  "metadata": {
    "processing_time_ms": 245,
    "num_sources_used": 3,
    "model": "gpt-4"
  }
}
```

#### GET /api/v1/health
Check system health.

**Response:**
```json
{
  "status": "healthy",
  "vector_db_loaded": true,
  "num_documents": 156,
  "timestamp": "2026-01-31T10:21:00Z"
}
```

## 🔍 Example Queries

Based on Python documentation:

```bash
# Understanding Python
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are Python key features?"}'

# Specific concepts
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do decorators work in Python?"}'

# Comparisons
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between list and tuple?"}'
```

## ⚙️ Configuration Options

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | Required | OpenAI API key |
| `TARGET_URL` | https://docs.python.org/3/ | Default crawl target |
| `MAX_PAGES` | 50 | Max pages to crawl |
| `CHUNK_SIZE` | 500 | Text chunk size (chars) |
| `CHUNK_OVERLAP` | 100 | Chunk overlap (chars) |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Sentence transformer model |
| `TOP_K_RESULTS` | 5 | Number of results to retrieve |
| `LLM_MODEL` | gpt-4 | OpenAI model name |
| `API_PORT` | 8000 | API server port |

## 🎯 Features Implemented

### Must-Have Features ✅
- [x] Website crawling
- [x] Text cleaning and chunking
- [x] Embedding generation
- [x] Vector database storage
- [x] Similarity search
- [x] Answer generation
- [x] REST API endpoint
- [x] Source attribution

### Additional Features ✅
- [x] Configurable parameters
- [x] Health check endpoint
- [x] Error handling
- [x] Logging
- [x] Unit tests
- [x] API documentation (Swagger)
- [x] Command-line scripts
- [x] Comprehensive README

## 📈 Performance Characteristics

- **Crawling Speed:** ~1-2 seconds per page (with rate limiting)
- **Embedding Generation:** ~100 chunks per second
- **Vector Search:** Sub-millisecond for 10K vectors
- **End-to-End Query:** 1-3 seconds (depends on LLM)

## 🔒 Security Considerations

- API key stored in environment variables
- Input validation with Pydantic
- Rate limiting recommended for production
- CORS configured (adjust for production)
- No sensitive data in logs

## 🐛 Known Limitations

1. Single-domain crawling only
2. No JavaScript-rendered content support
3. No authentication on API endpoints
4. Limited to text content (no images/videos)
5. English language optimized (multilingual models available)

## 🚀 Future Enhancements

- [ ] Add authentication (JWT/API keys)
- [ ] Support for PDF/document crawling
- [ ] Implement conversation memory
- [ ] Add hybrid search (keyword + semantic)
- [ ] Support for multiple vector stores
- [ ] Web UI for easier interaction
- [ ] Add monitoring/analytics
- [ ] Implement caching layer

## 📚 Learning Resources

- [RAG Paper](https://arxiv.org/abs/2005.11401)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Sentence-Transformers](https://www.sbert.net/)
- [FastAPI Docs](https://fastapi.tiangolo.com/)

## 💡 Tips for Customization

### For Different Websites

1. Adjust `MAX_PAGES` and `CRAWL_DEPTH` in build script
2. Modify URL filtering in `crawler.py` if needed
3. Customize text cleaning for specific HTML structures

### For Better Quality

1. Increase `CHUNK_SIZE` for more context
2. Use `all-mpnet-base-v2` for better embeddings
3. Use `gpt-4` for highest quality answers
4. Increase `TOP_K_RESULTS` for more comprehensive answers

### For Better Performance

1. Use `faiss-gpu` instead of `faiss-cpu`
2. Reduce `CHUNK_SIZE` and `MAX_PAGES`
3. Use `gpt-3.5-turbo` for faster responses
4. Implement caching for frequent queries

## ✨ Submission Details

### Repository Structure
```
main branch: Contains all production code
- All files committed
- .gitignore configured
- No sensitive data committed
```

### PR Submission
```
PR #1: main → feedback
- Title: "RAG Q&A Support Bot - Complete Implementation"
- Description: Full RAG pipeline with crawling, embeddings, vector store, and API
- All files included
- README.md comprehensive
- Tests included
```

## 🎓 What I Learned

1. **RAG Architecture:** Complete understanding of retrieval augmented generation
2. **Vector Databases:** FAISS implementation and similarity search
3. **Embeddings:** Semantic similarity and Sentence-Transformers
4. **API Design:** RESTful API with FastAPI
5. **Text Processing:** Chunking strategies and context preservation
6. **LLM Integration:** Prompt engineering for grounded responses

## 📧 Support

For questions or issues:
- Check QUICKSTART.md for common problems
- Review README.md for detailed documentation
- Create GitHub issue for bugs
- Refer to inline code comments

---

**Project Status: ✅ COMPLETE AND READY FOR SUBMISSION**

All requirements met, tested, and documented.
