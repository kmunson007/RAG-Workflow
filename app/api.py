# app/api.py
from fastapi import FastAPI
from pydantic import BaseModel
from app.chain import chain

app = FastAPI(title="AskYourDocs Vertex RAG")

class Query(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/query")
def query(q: Query):
    answer = chain.invoke({"question": q.question.strip()})
    return {"answer": answer}

