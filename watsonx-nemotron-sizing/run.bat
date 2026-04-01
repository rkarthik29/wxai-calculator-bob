@echo off
REM Quick start script for Watsonx.ai Nemotron Sizing Calculator (Windows)

echo 🚀 Starting Watsonx.ai Nemotron Sizing Calculator...
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo 📦 Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo 🔧 Activating virtual environment...
call venv\Scripts\activate.bat

REM Install/upgrade dependencies
echo 📥 Installing dependencies...
python -m pip install -q --upgrade pip
pip install -q -r requirements.txt

echo.
echo ✅ Setup complete!
echo 🌐 Opening Streamlit app...
echo.

REM Run the app
streamlit run app.py
