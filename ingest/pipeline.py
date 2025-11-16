# ingest/pipeline.py
from __future__ import annotations

import os
from pathlib import Path
from typing import List

from config.settings import settings

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_community.vectorstores import FAISS


def load_docs(data_dir: str | Path) -> List:
    docs: List = []
    data_dir = str(data_dir)
    for root, _, files in os.walk(data_dir):
        for f in files:
            path = os.path.join(root, f)
            ext = f.lower().split(".")[-1]
            if ext == "pdf":
                docs.extend(PyPDFLoader(path).load())
            elif ext in ("txt", "md"):
                docs.extend(TextLoader(path, encoding="utf-8").load())
    return docs


def chunk_docs(docs: List, chunk_size: int = 800, chunk_overlap: int = 120):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def build_embeddings():
    return VertexAIEmbeddings(
        model_name=settings.embedding_model,  # e.g., text-embedding-004
        project=settings.project_id,
        location=settings.location,
    )


def main():
    # This directory will now contain a FAISS index, not Chroma data
    Path(settings.chroma_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading documents from: {settings.data_dir}")
    docs = load_docs(settings.data_dir)
    if not docs:
        print("No documents found. Put PDFs or .txt in ./data and rerun.")
        return

    print(f"Loaded {len(docs)} raw docs. Chunking…")
    chunks = chunk_docs(docs)
    print(f"Created {len(chunks)} chunks.")

    embeddings = build_embeddings()
    print("Indexing into FAISS…")

    # Build FAISS vector store from the chunks
    vs = FAISS.from_documents(chunks, embeddings)

    # Persist to disk (directory = settings.chroma_dir, even though it's FAISS now)
    vs.save_local(str(settings.chroma_dir))

    print(
        f"Done. Vector store persisted at: {settings.chroma_dir} "
        f"(approx vectors={len(chunks)})"
    )


if __name__ == "__main__":
    main()

