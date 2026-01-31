# Quick Start Guide - RAG Q&A Support Bot

Get your RAG system up and running in 5 minutes!

## Prerequisites Check

```bash
# Check Python version (need 3.9+)
python --version

# Check pip
pip --version
```

## Installation Steps

### 1. Clone and Setup

```bash
# Clone repository
git clone <your-repo-url>
cd rag-qa-support-bot

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
nano .env  # or use your preferred editor
```

**Required in .env:**
```env
OPENAI_API_KEY=sk-your-api-key-here
```

### 3. Build Vector Index

Crawl a website and build the knowledge base:

```bash
python scripts/build_index.py --url https://docs.python.org/3/ --max-pages 20
```

This will:
- ✅ Crawl 20 pages from Python docs
- ✅ Extract and clean text
- ✅ Generate embeddings
- ✅ Save to vector database

**Expected output:**
```
================================================================================
RAG Vector Index Builder
================================================================================
[STEP 1/5] Crawling website...
✓ Crawled 20 pages
[STEP 2/5] Processing and chunking text...
✓ Created 156 text chunks
[STEP 3/5] Generating embeddings...
✓ Generated 156 embeddings with dimension 384
[STEP 4/5] Building vector store...
✓ Added 156 vectors to store
[STEP 5/5] Saving vector store...
✓ Saved vector store to ./vector_store
BUILD COMPLETE!
```

### 4. Start API Server

```bash
python main.py
```

**You should see:**
```
================================================================================
Starting RAG Q&A Support Bot API
================================================================================
Host: 0.0.0.0
Port: 8000
API Docs: http://localhost:8000/docs
Health Check: http://localhost:8000/api/v1/health
```

### 5. Test the API

**Option A: Using cURL**

```bash
# Test health check
curl http://localhost:8000/api/v1/health

# Ask a question
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'
```

**Option B: Using the test script**

```bash
bash scripts/test_api.sh
```

**Option C: Using the interactive docs**

1. Open browser: `http://localhost:8000/docs`
2. Click on `/api/v1/ask` endpoint
3. Click "Try it out"
4. Enter your question
5. Click "Execute"

## Example Questions to Try

Based on Python docs (if you crawled Python documentation):

```json
{"question": "What are Python's key features?"}
{"question": "How do you define a function in Python?"}
{"question": "What is the difference between list and tuple?"}
{"question": "Explain Python decorators"}
```

## Troubleshooting

### Issue: "Vector store not loaded"

**Solution:** Run the build_index.py script first:
```bash
python scripts/build_index.py --url https://example.com --max-pages 50
```

### Issue: "OpenAI API key not set"

**Solution:** Add your API key to .env file:
```env
OPENAI_API_KEY=sk-your-actual-key-here
```

### Issue: "Module not found"

**Solution:** Make sure virtual environment is activated and dependencies installed:
```bash
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### Issue: "Out of memory"

**Solution:** Reduce the number of pages or use a smaller embedding model:
```bash
# In .env file:
EMBEDDING_MODEL=all-MiniLM-L6-v2  # This is the smallest model
MAX_PAGES=20  # Reduce number of pages
```

## Next Steps

### Customize for Your Website

```bash
# Crawl your own website
python scripts/build_index.py \
  --url https://your-website.com \
  --max-pages 100 \
  --depth 3
```

### Adjust Chunk Size

Edit `.env` file:
```env
CHUNK_SIZE=800        # Larger chunks = more context
CHUNK_OVERLAP=150     # More overlap = better continuity
```

### Use Different Embedding Model

Edit `.env` file:
```env
# Options:
EMBEDDING_MODEL=all-MiniLM-L6-v2          # Fast, 384 dim
EMBEDDING_MODEL=all-mpnet-base-v2         # Better quality, 768 dim
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2  # Multilingual
```

### Change LLM Model

Edit `.env` file:
```env
# Options:
LLM_MODEL=gpt-4              # Best quality
LLM_MODEL=gpt-4-turbo        # Faster
LLM_MODEL=gpt-3.5-turbo      # Budget-friendly
```

## Project Structure

```
rag-qa-support-bot/
├── crawler.py              # Web crawling
├── text_processor.py       # Text cleaning and chunking
├── embeddings.py           # Embedding generation
├── vector_store.py         # FAISS vector database
├── generator.py            # Answer generation
├── api.py                  # FastAPI application
├── main.py                 # Entry point
├── scripts/
│   ├── build_index.py     # Build vector index
│   └── test_api.sh        # API testing
├── requirements.txt       # Python dependencies
├── .env.example           # Environment template
└── README.md             # Full documentation
```

## API Reference

### POST /api/v1/ask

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

### GET /api/v1/health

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

## Performance Tips

1. **Start small:** Test with 20-50 pages first
2. **Use GPU:** If available, install `faiss-gpu` instead of `faiss-cpu`
3. **Batch processing:** Process embeddings in batches
4. **Cache results:** Consider adding Redis for caching
5. **Rate limiting:** Add rate limiting for production

## Getting Help

- 📖 Full documentation: See README.md
- 🐛 Report issues: Create GitHub issue
- 💡 Feature requests: Create GitHub discussion
- 📧 Contact: See README for contact info

## Success Checklist

- [x] Python 3.9+ installed
- [x] Virtual environment created and activated
- [x] Dependencies installed
- [x] .env file configured with OpenAI API key
- [x] Vector index built successfully
- [x] API server running
- [x] Test query returns answer
- [x] Ready to customize for your use case!

---

**Congratulations! Your RAG Q&A Support Bot is ready to use! 🎉**
