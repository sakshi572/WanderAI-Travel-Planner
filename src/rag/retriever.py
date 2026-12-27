"""Semantic retrieval helper with optional city metadata filtering and citation formatting."""

from __future__ import annotations

from typing import Any

from src.config import Settings
from src.rag.vector_store import get_vector_store


def retrieve_chunks(
    query: str,
    settings: Settings,
    *,
    city: str | None = None,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the most relevant Wikivoyage chunks with normalized citation records."""
    k = top_k or settings.rag_top_k
    store = get_vector_store(settings)
    where_filter = {"city_key": city.strip().lower()} if city else None

    docs_and_scores = store.similarity_search_with_score(query, k=k, filter=where_filter)
    results: list[dict[str, Any]] = []
    for doc, score in docs_and_scores:
        meta = doc.metadata or {}
        results.append(
            {
                "text": doc.page_content,
                "score": float(score),
                "city": meta.get("city", ""),
                "section": meta.get("section", ""),
                "source_url": meta.get("source_url", ""),
                "source_license": meta.get("source_license", "CC BY-SA 4.0"),
                "fetched_at": meta.get("fetched_at", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "source_type": "wikivoyage_rag",
            }
        )
    return results
