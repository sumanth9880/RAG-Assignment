"""
Main entry point for the RAG Q&A Support Bot API.
"""

import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()


if __name__ == "__main__":
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    reload = os.getenv("API_RELOAD", "true").lower() == "true"
    
    print("=" * 80)
    print("Starting RAG Q&A Support Bot API")
    print("=" * 80)
    print(f"Host: {host}")
    print(f"Port: {port}")
    print(f"API Docs: http://localhost:{port}/docs")
    print(f"Health Check: http://localhost:{port}/api/v1/health")
    print("=" * 80)
    
    uvicorn.run(
        "api:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )