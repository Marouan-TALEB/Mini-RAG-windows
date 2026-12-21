# Mini RAG (Windows)

A lightweight local Retrieval-Augmented Generation (RAG) app for Windows built with Python, Ollama, and ChromaDB. It embeds documents locally with `nomic-embed-text` and answers questions using a local Ollama model (`lfm3`) with no external API calls.

## Files
- `main.py` — indexing, embedding, retrieval, and chat loop
- `requirements.txt` — Python dependencies
- `start.bat` — Windows launcher script

## Prerequisites
- Windows with Python 3.9+
- [Ollama](https://ollama.com/) installed and running locally
- Required models pulled in Ollama:
  ```powershell
  ollama pull nomic-embed-text
  ollama pull lfm3
  ```

## Usage
1. Put your documents inside the `documents/` folder (ignored by git).
2. Run `start.bat` (or activate your venv, install `requirements.txt`, and run `python main.py`).
