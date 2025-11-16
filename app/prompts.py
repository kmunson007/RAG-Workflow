# app/prompts.py
from langchain.prompts import ChatPromptTemplate

SYSTEM = """You are a careful assistant. Answer ONLY using the provided CONTEXT.
If the answer is not in the context, say you don’t have enough information.
Cite sources like [1], [2] matching the context blocks below."""

USER = """Question:
{question}

CONTEXT:
{context}

Rules:
- Use only the context.
- Provide citations like [1], [2].
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", USER),
])

