#!/bin/bash
# Quick start script for Watsonx.ai Nemotron Sizing Calculator

echo "🚀 Starting Watsonx.ai Nemotron Sizing Calculator..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install/upgrade dependencies
echo "📥 Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo ""
echo "✅ Setup complete!"
echo "🌐 Opening Streamlit app..."
echo ""

# Run the app
streamlit run app.py
