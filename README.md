# AskYourDocs-Vertex — A Minimal, Production-Grade RAG Pipeline With Vertex AI + FAISS

This repository contains a clean, reliable Retrieval-Augmented Generation (RAG) pipeline built with:

* **Google Cloud Vertex AI** (for embeddings + Gemini)
* **FAISS** (for GPU-free, 100% local vector search)
* **LangChain community loaders**
* **A simple, testable architecture** that you can run end‑to‑end from your laptop.

It is intentionally written in a very clear, step‑by‑step style so anyone with modest technical knowledge can understand and extend the project.

---

## 🚀 What This Project Does

This repo demonstrates the full RAG workflow:

### **1. Load documents**

Anything placed in the `/data` folder (PDF or text) is automatically:

* Discovered
* Loaded with the correct document loader

### **2. Chunk documents**

Documents are split into overlapping chunks using a `RecursiveCharacterTextSplitter`, which improves retrieval quality.

### **3. Embed chunks with Vertex AI**

Each text chunk is embedded using Google’s **text-embedding‑004** model.

### **4. Store embeddings locally using FAISS**

Instead of ChromaDB, this project uses FAISS because it is:

* Fast
* Stable on Windows
* Zero‑configuration
* Easy to ship and reload

### **5. Query the vector store**

At runtime, the pipeline retrieves the most relevant chunks using:

* Plain similarity search
* Similarity search with scores
* MMR (diversified search)

### **6. Feed retrieved context into Gemini**

Gemini (default: **gemini‑2.0‑flash‑001**) receives:

* User question
* Retrieved context
  …and produces the final answer.

---

## 🧩 Repository Structure

```
askyourdocs-vertex/
│
├── app/
│   ├── api.py                 # (Optional) API example for serving responses
│   ├── chain.py               # Core RAG chain (retriever + Gemini)
│   └── prompts.py             # Prompt templates for LLM
│
├── config/
│   ├── settings.py            # Loads env vars (project ID, model names, etc.)
│   └── __init__.py
│
├── data/                      # Place your PDFs/text files here
│   └── *.pdf
│
├── ingest/
│   ├── pipeline.py            # Load → chunk → embed → save FAISS
│   ├── quick_embed_check.py   # Verifies Vertex AI embeddings
│   └── __init__.py
│
├── scripts/                   # Helpful diagnostics
│   ├── check_store.py         # Verify FAISS index count
│   ├── debug_retrieval.py     # View raw retrieval results
│   ├── query_cli.py           # Ask a question from command line
│   └── quick_chat_check.py    # Simple Gemini test
│
└── README.md                  # You're reading it!
```

---

## 🔧 Setup Instructions

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/askyourdocs-vertex.git
cd askyourdocs-vertex
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create your `.env` file

```
PROJECT_ID=your-project-id
LOCATION=us-central1
BUCKET=askyourdocs-bucket
EMBEDDING_MODEL=text-embedding-004
INDEX_NAME=askyourdocs
DATA_DIR=./data
CHROMA_DIR=./vectorstore
```

### 5. Ingest your documents

```bash
python -m ingest.pipeline
```

You should see something like:

```
Done. Vector store persisted at: vectorstore (approx vectors=16)
```

### 6. Query the system

```bash
python -m scripts.query_cli "What does this document say about tracking ML experiments?"
```

---

## 🧪 Debug Tools

* **check_store.py** — Confirms FAISS vector count
* **debug_retrieval.py** — Shows which chunks your question retrieves
* **quick_embed_check.py** — Checks Vertex embeddings pipeline
* **quick_chat_check.py** — Verifies Gemini connectivity

These scripts make the entire system transparent and easy to debug.

---

## 🧱 Why This Project Is Useful

This repo is perfect if you want to learn how a real‑world RAG system works but without the typical complications of:

* Docker
* Cloud deployments
* ChromaDB server issues
* Kubernetes
* Agent frameworks

It’s simple, clean, and uses exactly the same architecture that powers dozens of production RAG systems.

---

## 🧭 Next Steps

You can extend this project by:

* Adding a Streamlit or FastAPI front‑end
* Connecting to Vertex AI Search or Agent Builder
* Adding more loaders (Google Docs, HTML, Confluence)
* Using metadata filters
* Using cached embeddings

If you want help with any of those, just ask — happy to build it with you.

---

## 👋 Author

Project concept + implementation walkthrough by **ChatGPT**, refined and executed by **Ken Munson**.

Ken also wrote a great blog post summarizing the project — check it out if you came from there! 🚀
