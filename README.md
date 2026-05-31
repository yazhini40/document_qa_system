# 📄 Document Q&A System

A production-grade Retrieval Augmented Generation (RAG) system that answers questions from PDF documents with cited sources.

## 🚀 Features

- **PDF Ingestion** — Automatically loads and processes PDF documents
- **Smart Chunking** — Splits documents into 512-token chunks with 15% overlap
- **Free Embeddings** — Uses `sentence-transformers/all-MiniLM-L6-v2` locally
- **Vector Storage** — Stores embeddings in Qdrant cloud vector database
- **Hybrid Retrieval** — Combines semantic search + BM25 keyword search
- **RRF Fusion** — Merges results using Reciprocal Rank Fusion
- **Neural Reranking** — Reranks results using FlashRank for precision
- **LLM Answer Generation** — Uses Llama 3.3 70B via Groq API
- **Cited Answers** — Every answer includes source document and page number

## 🏗️ Architecture

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| Embeddings | sentence-transformers |
| Vector Database | Qdrant Cloud |
| Keyword Search | BM25 |
| Reranking | FlashRank |
| LLM | Llama 3.3 70B via Groq |
| Framework | LangChain |

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/document-qa-system.git
cd document-qa-system
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
Create a `.env` file in the root folder:

### 5. Add your PDF files
Drop your PDF files into the `data/` folder.

### 6. Run ingestion
```bash
python src/ingest.py
```

### 7. Start asking questions
```bash
python src/main.py
```

## 📁 Project Structure
## 🔑 API Keys Required

- **Groq API** — Free at [console.groq.com](https://console.groq.com)
- **Qdrant Cloud** — Free at [cloud.qdrant.io](https://cloud.qdrant.io)

## 💡 How It Works

1. Ingestion — PDFs are loaded, split into chunks, converted to embeddings, and stored in Qdrant
2. Retrieval — User question triggers both semantic search and BM25 keyword search
3. Fusion — RRF combines both result sets, rewarding chunks that appear in both
4. Reranking — FlashRank reranks fused results by true relevance
5. Generation — Top 5 chunks are passed to Llama 3.3 70B which generates a cited answer