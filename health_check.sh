#!/bin/bash

echo "Health Check for Meeting Summarizer Services"
echo "==========================================="

# Check vLLM service
echo "Checking vLLM service on port 8001..."
if curl -s http://localhost:8001/v1/models > /dev/null; then
    echo "✅ vLLM service is running"
    echo "Available models:"
    curl -s http://localhost:8001/v1/models | python -m json.tool
else
    echo "❌ vLLM service is not responding"
fi

echo ""

# Check FastAPI service
echo "Checking FastAPI service on port 8000..."
if curl -s http://localhost:8000/ > /dev/null; then
    echo "✅ FastAPI service is running"
else
    echo "❌ FastAPI service is not responding"
fi

echo ""
echo "Health check completed!"