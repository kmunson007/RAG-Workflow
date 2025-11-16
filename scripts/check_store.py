# scripts/check_store.py
from __future__ import annotations

from pathlib import Path

from langchain_google_vertexai import VertexAIEmbeddings
from langchain_community.vectorstores import FAISS

from config.settings import settings


def main():
    store_path = Path(settings.chroma_dir)
    print(f"\nChecking FAISS store at: {store_path}")
    print(f"Collection name (logical): {settings.index_name}\n")

    if not store_path.exists():
        print("  (Directory does not exist yet. Run `python -m ingest.pipeline` first.)")
        return

    # Same embeddings config as ingest
    emb = VertexAIEmbeddings(
        model_name=settings.embedding_model,
        project=settings.project_id,
        location=settings.location,
    )

    # allow_dangerous_deserialization is required for FAISS.load_local
    vs = FAISS.load_local(
        str(store_path),
        emb,
        allow_dangerous_deserialization=True,
    )

    # FAISS index is stored in vs.index
    count = getattr(getattr(vs, "index", None), "ntotal", None)

    if count is None:
        print("Could not determine vector count from FAISS index.")
    else:
        print(f"Vector count: {count}")

    # Optionally, show a tiny sample doc
    try:
        sample_docs = vs.similarity_search("test", k=1)
        if sample_docs:
            print("\nSample doc metadata:", sample_docs[0].metadata)
            print("Sample doc snippet:", sample_docs[0].page_content[:200], "…")
    except Exception as e:
        print(f"\n(similarity_search test failed: {e})")


if __name__ == "__main__":
    main()

