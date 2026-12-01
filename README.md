# Memory-Augmented AI Assistant

A local AI assistant that combines **RAG (Retrieval-Augmented Generation)** with **persistent semantic memory**.

## Features

- PDF document question answering
- Persistent user memory
- Semantic search with ChromaDB
- Local LLM using Ollama
- Qwen 2.5 Coder 3B
- HuggingFace embeddings
- Hallucination-resistant document grounding
- Source/page-aware answers
- Streamlit chat interface

## Tech Stack

- Python
- Streamlit
- LangChain
- Ollama
- Qwen 2.5 Coder 3B
- ChromaDB
- HuggingFace Embeddings
- PyPDF
- Sentence Transformers

## How It Works

### Document RAG

PDF → Text Splitting → Embeddings → ChromaDB → Semantic Retrieval → Qwen → Answer

### Persistent Memory

User Message → Fact Extraction → Validation → Duplicate Check → ChromaDB

The assistant stores meaningful user information rather than storing every conversation message.

## Project Structure

```text
memory-ai-assistant/
├── cli_app.py
├── streamlit_app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── memory.py
│   └── rag.py
├── assets/
└── static/