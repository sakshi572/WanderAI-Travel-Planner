"""Persistent ChromaDB vector store wrapper built on langchain-chroma."""

from __future__ import annotations

from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import Settings
from src.rag.embeddings import build_embeddings
from src.rag.preprocessor import TextChunk

COLLECTION_NAME = "wanderai_wikivoyage"


def get_chroma_client(settings: Settings) -> chromadb.PersistentClient:
    settings.ensure_dirs()
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def get_vector_store(settings: Settings) -> Chroma:
    """Open or create the persistent WanderAI ChromaDB collection."""
    client = get_chroma_client(settings)
    embeddings = build_embeddings(settings)
    return Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        collection_metadata={
            "embed_model": settings.ollama_embed_model,
            "chunk_size": str(settings.rag_chunk_size),
            "chunk_overlap": str(settings.rag_chunk_overlap),
        },
    )


def upsert_chunks(chunks: list[TextChunk], settings: Settings) -> int:
    """Upsert deterministic TextChunk records into ChromaDB without creating duplicates."""
    if not chunks:
        return 0
    store = get_vector_store(settings)
    docs = [Document(page_content=c.text, metadata=c.metadata) for c in chunks]
    ids = [c.chunk_id for c in chunks]
    store.add_documents(documents=docs, ids=ids)
    return len(chunks)


def collection_stats(settings: Settings) -> dict[str, Any]:
    """Return lightweight stats about the persisted ChromaDB collection without calling Ollama."""
    settings.ensure_dirs()
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    names = [c.name if hasattr(c, "name") else str(c) for c in client.list_collections()]
    if COLLECTION_NAME not in names:
        return {"exists": False, "collection_name": COLLECTION_NAME, "count": 0, "metadata": {}}
    col = client.get_collection(name=COLLECTION_NAME)
    return {
        "exists": True,
        "collection_name": COLLECTION_NAME,
        "count": col.count(),
        "metadata": col.metadata or {},
    }
