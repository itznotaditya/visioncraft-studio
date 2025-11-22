#!/bin/bash

echo "========================================"
echo "Multi Vision-Language Captioning System"
echo "Starting Backend Server"
echo "========================================"
echo ""

# Activate virtual environment
source venv/bin/activate

# Navigate to backend directory
cd backend

# Start Flask server
echo "Starting Flask server on http://localhost:5000"
echo ""
python app.py
