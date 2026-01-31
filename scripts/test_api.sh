#!/bin/bash

# Test script for RAG Q&A Support Bot API

API_URL="http://localhost:8000"

echo "=========================================="
echo "RAG Q&A Support Bot - API Test Script"
echo "=========================================="
echo ""

# Test 1: Health Check
echo "[1/3] Testing health check endpoint..."
curl -s -X GET "${API_URL}/api/v1/health" | jq '.'
echo ""
echo ""

# Test 2: Ask a question
echo "[2/3] Testing Q&A endpoint with sample question..."
curl -s -X POST "${API_URL}/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic of this documentation?",
    "top_k": 3
  }' | jq '.'
echo ""
echo ""

# Test 3: Ask another question
echo "[3/3] Testing with different question..."
curl -s -X POST "${API_URL}/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Can you summarize the key features?",
    "top_k": 5
  }' | jq '.'
echo ""
echo ""

echo "=========================================="
echo "Test complete!"
echo "=========================================="
echo ""
echo "View full API documentation at: ${API_URL}/docs"
