"""Retrieval evaluation metrics (Hit@K and MRR) for the Wikivoyage ChromaDB index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from src.config import Settings


def compute_retrieval_metrics(
    queries: list[dict[str, Any]],
    retriever_fn: Callable[[str, str | None, int], list[dict[str, Any]]],
    *,
    k_values: tuple[int, ...] = (3, 5),
    use_city_filter: bool = True,
) -> dict[str, Any]:
    """Evaluate Hit@K and Mean Reciprocal Rank (MRR) against expected city/section substrings.

    Each query item should look like:
      {"query": "...", "city": "Jaipur", "expected_section": "See"}
    """
    if not queries:
        return {"query_count": 0, "mrr": 0.0, "hit_at": {k: 0.0 for k in k_values}, "details": []}

    max_k = max(k_values)
    hit_counts = {k: 0 for k in k_values}
    rr_sum = 0.0
    details: list[dict[str, Any]] = []

    for item in queries:
        query_text = item["query"]
        city = item.get("city") if use_city_filter else None
        expected_section = (item.get("expected_section") or "").strip().lower()
        expected_city = (item.get("city") or "").strip().lower()

        retrieved = retriever_fn(query_text, city, max_k)
        first_rank: int | None = None
        for rank, chunk in enumerate(retrieved, start=1):
            c_city = (chunk.get("city") or "").lower()
            c_section = (chunk.get("section") or "").lower()
            city_match = (not expected_city) or (expected_city in c_city)
            sec_match = (not expected_section) or (expected_section in c_section)
            if city_match and sec_match:
                first_rank = rank
                break

        if first_rank is not None:
            rr_sum += 1.0 / first_rank
            for k in k_values:
                if first_rank <= k:
                    hit_counts[k] += 1

        details.append(
            {
                "query": query_text,
                "city": item.get("city", ""),
                "expected_section": item.get("expected_section", ""),
                "first_relevant_rank": first_rank,
                "top_matches": [
                    f"{c.get('city', '')} / {c.get('section', '')}" for c in retrieved[:3]
                ],
            }
        )

    n = len(queries)
    return {
        "query_count": n,
        "use_city_filter": use_city_filter,
        "mrr": round(rr_sum / n, 4),
        "hit_at": {k: round(hit_counts[k] / n, 4) for k in k_values},
        "details": details,
    }


def load_eval_queries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "queries" in data:
        return list(data["queries"])
    return list(data)


def run_chroma_eval(
    queries_path: Path,
    settings: Settings,
    *,
    use_city_filter: bool = True,
) -> dict[str, Any]:
    """Run live retrieval evaluation against the persisted ChromaDB collection."""
    from src.rag.retriever import retrieve_chunks

    queries = load_eval_queries(queries_path)
    return compute_retrieval_metrics(
        queries,
        lambda q, city, k: retrieve_chunks(q, settings, city=city, top_k=k),
        k_values=(3, 5),
        use_city_filter=use_city_filter,
    )
