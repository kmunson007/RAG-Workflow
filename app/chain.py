# app/chain.py
from __future__ import annotations
from typing import List
from chromadb.config import Settings as ChromaSettings
from langchain.schema import Document
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableMap
from app.prompts import PROMPT

from langchain_community.vectorstores import FAISS
from langchain_google_vertexai import VertexAIEmbeddings
from config.settings import settings


def get_vectorstore():
    emb = VertexAIEmbeddings(
        model_name=settings.embedding_model,
        project=settings.project_id,
        location=settings.location,
    )
    return FAISS.load_local(
        str(settings.chroma_dir),
        emb,
        allow_dangerous_deserialization=True,
    )

vs = get_vectorstore()
retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 8})

def format_context(docs: List[Document]) -> str:
    lines = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        title = meta.get("title", "")
        section = meta.get("section", "")
        page = meta.get("page_range", meta.get("page", "?"))
        header = f"[{i}] {title}{' — ' + section if section else ''} p.{page}"
        lines.append(f"{header}\n{d.page_content}")
    return "\n\n".join(lines)

# Build retriever (tune k as needed)
_vs = get_vectorstore()
retriever = _vs.as_retriever(search_kwargs={"k": 8})

# Vertex AI chat model (Gemini). Keep temperature low for grounded answers.
llm = ChatVertexAI(
    model=settings.chat_model,
    temperature=0.2,
    project=settings.project_id,
    location=settings.location,
)

# Runnable chain:
# 1) retrieve docs
# 2) format context
# 3) prompt + llm
chain = (
    RunnableMap({
        "question": lambda x: x["question"],
        "docs": lambda x: retriever.invoke(x["question"]),
    })
    | RunnableMap({
        "question": lambda x: x["question"],
        "context":  lambda x: format_context(x["docs"]),
    })
    | PROMPT
    | llm
    | StrOutputParser()
)

