"""CLI script to fetch, preprocess, and index Wikivoyage travel guides into ChromaDB.

Usage:
    python -m src.rag.ingest --destinations Jaipur Kyoto Paris
    python -m src.rag.ingest --all
    python -m src.rag.ingest --all --skip-embed   # fetch & chunk only (no Ollama required)
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from src.config import DEFAULT_STARTER_DESTINATIONS, Settings, get_settings
from src.data_sources.wikivoyage import fetch_wikivoyage_page
from src.db.repository import DatabaseRepository
from src.rag.preprocessor import preprocess_wikivoyage_record


def ingest_destinations(
    destinations: list[str],
    settings: Settings,
    *,
    force_refresh: bool = False,
    skip_embed: bool = False,
) -> dict[str, Any]:
    """Fetch, preprocess, save JSONL chunks, and optionally upsert into ChromaDB."""
    settings.ensure_dirs()
    repo = DatabaseRepository(settings.sqlite_db_path)

    all_chunks = []
    summary: dict[str, Any] = {"indexed": [], "failed": [], "total_chunks": 0, "embedded": not skip_embed}

    for city in destinations:
        try:
            record = fetch_wikivoyage_page(city, settings, force_refresh=force_refresh)
            chunks = preprocess_wikivoyage_record(
                record,
                chunk_size=settings.rag_chunk_size,
                chunk_overlap=settings.rag_chunk_overlap,
            )
            jsonl_path = settings.processed_data_dir / f"{city.strip().lower().replace(' ', '_')}.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as fh:
                for chunk in chunks:
                    fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

            if not skip_embed:
                from src.rag.vector_store import upsert_chunks

                upsert_chunks(chunks, settings)
                status = "indexed"
            else:
                status = "chunked_only"

            repo.upsert_rag_source(
                page_title=record["title"],
                city=record["title"],
                source_url=record["source_url"],
                chunk_count=len(chunks),
                status=status,
            )
            all_chunks.extend(chunks)
            summary["indexed"].append(
                {
                    "city": record["title"],
                    "chunks": len(chunks),
                    "from_cache": record.get("from_cache", False),
                    "status": status,
                }
            )
        except Exception as exc:
            summary["failed"].append({"city": city, "error": str(exc)})

    summary["total_chunks"] = len(all_chunks)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest Wikivoyage travel guides into WanderAI RAG store.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--destinations", nargs="+", help="List of Wikivoyage destination titles to ingest.")
    group.add_argument("--all", action="store_true", help="Ingest the curated starter destination list.")
    parser.add_argument("--force", action="store_true", help="Bypass cached raw Wikivoyage downloads.")
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="Download and chunk guides to data/processed/ without calling Ollama embeddings.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    destinations = list(DEFAULT_STARTER_DESTINATIONS) if args.all else list(args.destinations)
    result = ingest_destinations(
        destinations,
        settings,
        force_refresh=args.force,
        skip_embed=args.skip_embed,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["indexed"] else 1


if __name__ == "__main__":
    sys.exit(main())
