"""Unit tests for Hit@K/MRR retrieval evaluation and JSON extraction."""

from src.agent.planner import extract_json_object
from src.eval.rag_eval import compute_retrieval_metrics


def test_compute_retrieval_metrics_exact_scores():
    queries = [
        {"city": "Jaipur", "query": "forts", "expected_section": "See"},
        {"city": "Paris", "query": "metro", "expected_section": "Get around"},
    ]

    def fake_retriever(query: str, city: str | None, k: int):
        if "forts" in query:
            return [
                {"city": "Jaipur", "section": "See > Forts"},
                {"city": "Jaipur", "section": "Eat"},
            ]
        return [
            {"city": "Paris", "section": "See"},
            {"city": "Paris", "section": "Eat"},
            {"city": "Paris", "section": "Get around"},
        ]

    res = compute_retrieval_metrics(queries, fake_retriever, k_values=(1, 3))
    assert res["query_count"] == 2
    assert res["hit_at"][1] == 0.5
    assert res["hit_at"][3] == 1.0
    assert res["mrr"] == round((1.0 + (1.0 / 3.0)) / 2.0, 4)


def test_extract_json_object_handles_markdown_fences():
    raw = 'Here is your plan:\n```json\n{"title": "Test", "destination": "Goa"}\n```'
    parsed = extract_json_object(raw)
    assert parsed["title"] == "Test"
    assert parsed["destination"] == "Goa"
