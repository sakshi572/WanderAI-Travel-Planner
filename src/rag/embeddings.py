"""Local Ollama embedding wrapper supporting nomic-embed-text task prefixes."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from src.config import Settings


class PrefixedOllamaEmbeddings(Embeddings):
    """Wrap OllamaEmbeddings to apply nomic-embed-text search prefixes cleanly.

    nomic-embed-text expects 'search_document:' for indexed passages and
    'search_query:' for retrieval queries to maximize cosine similarity quality.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        use_nomic_prefixes: bool = True,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.use_nomic_prefixes = use_nomic_prefixes and "nomic" in model.lower()
        self._inner = OllamaEmbeddings(model=model, base_url=base_url)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.use_nomic_prefixes:
            texts = [
                t if t.startswith("search_document:") else f"search_document: {t}" for t in texts
            ]
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if self.use_nomic_prefixes and not text.startswith("search_query:"):
            text = f"search_query: {text}"
        return self._inner.embed_query(text)


def build_embeddings(settings: Settings) -> PrefixedOllamaEmbeddings:
    """Create the configured local Ollama embedding model."""
    return PrefixedOllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
        use_nomic_prefixes=settings.use_nomic_prefixes,
    )
