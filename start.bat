
@echo off
title Mini RAG Launcher

cd /d "%~dp0"

echo ==============================
echo       MINI RAG STARTING
echo ==============================

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python virtual environment not found!
    pause
    exit /b 1
)

echo Starting Streamlit...
start "" http://localhost:8501

.venv\Scripts\python.exe -m streamlit run main.py

echo.
echo Mini RAG stopped.
pause
