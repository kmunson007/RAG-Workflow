# scripts/debug_retrieval.py
from __future__ import annotations

from pathlib import Path

from langchain_google_vertexai import VertexAIEmbeddings
from langchain_community.vectorstores import FAISS

from config.settings import settings


def build_embeddings() -> VertexAIEmbeddings:
    """Create the same embedding object used in ingest.pipeline."""
    return VertexAIEmbeddings(
        model_name=settings.embedding_model,
        project=settings.project_id,
        location=settings.location,
    )


def pretty_doc(doc, score: float | None = None, idx: int | None = None) -> None:
    """Nicely print a retrieved document with metadata + snippet."""
    meta = getattr(doc, "metadata", {}) or {}

    prefix = ""
    if idx is not None:
        prefix += f"[{idx}] "
    if score is not None:
        prefix += f"(score={score:.3f}) "

    title = meta.get("title") or meta.get("source") or "<no-title>"
    page = meta.get("page_label") or meta.get("page")
    loc = f"page {page}" if page is not None else ""

    print(f"{prefix}{title} {loc}")
    snippet = (doc.page_content or "").strip().replace("\n", " ")
    if snippet:
        print("   ", snippet[:220], "..." if len(snippet) > 220 else "")
    print()


def main() -> None:
    store_dir = Path(settings.chroma_dir).resolve()
    print(f"\nChecking FAISS store at: {store_dir}")
    print(f"Collection name (logical): {settings.index_name}\n")

    emb = build_embeddings()

    # Load the FAISS index that ingest.pipeline saved with `save_local`
    vs = FAISS.load_local(
        str(store_dir),
        emb,
        allow_dangerous_deserialization=True,  # required in recent langchain_community
    )

    # FAISS index size
    index = getattr(vs, "index", None)
    total_vecs = index.ntotal if index is not None else 0
    print(f"Vector count (FAISS index.ntotal): {total_vecs}")
    if total_vecs == 0:
        print("\n(No vectors present — re-run ingest.pipeline.)")
        return

    query = "practice questions"
    print(f"\n--- similarity_search_with_score (k=5) for query: {query!r} ---")
    docs_scores = vs.similarity_search_with_score(query, k=5)
    if not docs_scores:
        print("No docs returned from similarity_search_with_score.")
    else:
        for i, (doc, score) in enumerate(docs_scores, 1):
            pretty_doc(doc, score=score, idx=i)

    print(f"\n--- max_marginal_relevance_search (k=5, fetch_k=10) ---")
    mmr_docs = vs.max_marginal_relevance_search(query, k=5, fetch_k=10)
    if not mmr_docs:
        print("No docs returned from max_marginal_relevance_search.")
    else:
        for i, doc in enumerate(mmr_docs, 1):
            pretty_doc(doc, idx=i)


if __name__ == "__main__":
    main()

