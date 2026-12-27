"""Centralized runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw: str, fallback_rel: str) -> Path:
    path = Path(raw or fallback_rel)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


DEFAULT_STARTER_DESTINATIONS: tuple[str, ...] = (
    "Jaipur",
    "Goa",
    "Kochi",
    "Varanasi",
    "Delhi",
    "Mumbai",
    "Bengaluru",
    "Kyoto",
    "Tokyo",
    "Bangkok",
    "Singapore",
    "Paris",
    "Rome",
    "London",
    "Amsterdam",
)


@dataclass(frozen=True)
class Settings:
    """Application settings with safe local defaults."""

    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_llm_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_LLM_MODEL", "llama3.2:3b")
    )
    ollama_embed_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    )
    ollama_timeout_seconds: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
    )
    user_agent: str = field(
        default_factory=lambda: os.getenv(
            "WANDERAI_USER_AGENT",
            "WanderAI-StudentProject/1.0 (replace-with-your-email@example.com)",
        )
    )

    data_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("DATA_DIR", ""), "data"))
    chroma_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("CHROMA_DIR", ""), "data/chroma_db")
    )
    sqlite_db_path: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("SQLITE_DB_PATH", ""), "data/wanderai.db")
    )

    rag_chunk_size: int = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE", "800")))
    rag_chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
    )
    rag_top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))
    use_nomic_prefixes: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("USE_NOMIC_PREFIXES"), default=True)
    )

    http_timeout_seconds: int = field(
        default_factory=lambda: int(os.getenv("HTTP_TIMEOUT_SECONDS", "20"))
    )
    weather_cache_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("WEATHER_CACHE_TTL_HOURS", "6"))
    )
    currency_cache_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("CURRENCY_CACHE_TTL_HOURS", "12"))
    )
    osm_cache_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("OSM_CACHE_TTL_HOURS", "168"))
    )
    wikivoyage_cache_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("WIKIVOYAGE_CACHE_TTL_HOURS", "720"))
    )
    wikivoyage_request_delay_seconds: float = field(
        default_factory=lambda: float(os.getenv("WIKIVOYAGE_REQUEST_DELAY_SECONDS", "0.5"))
    )
    nominatim_request_delay_seconds: float = field(
        default_factory=lambda: float(os.getenv("NOMINATIM_REQUEST_DELAY_SECONDS", "1.1"))
    )

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def eval_data_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def http_headers(self) -> dict[str, str]:
        return {"User-Agent": self.user_agent, "Accept": "application/json"}

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.eval_data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a fresh Settings object reflecting current environment variables."""
    return Settings()
