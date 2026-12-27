"""Clean and section-split Wikivoyage plain-text guides into metadata-rich RAG chunks."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from typing import Any

SKIP_SECTIONS: frozenset[str] = frozenset(
    {
        "see also",
        "external links",
        "references",
        "go next",
        "connect",
        "cope",
    }
)

HEADING_RE = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$", re.MULTILINE)


@dataclass(frozen=True)
class TextChunk:
    """Single preprocessed document chunk ready for embedding and ChromaDB indexing."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_text(raw: str) -> str:
    """Collapse excessive whitespace and remove stray template/control artifacts."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_by_sections(extract: str) -> list[tuple[str, str]]:
    """Split MediaWiki plain-text extract into (section_path, body_text) pairs."""
    cleaned = normalize_text(extract)
    matches = list(HEADING_RE.finditer(cleaned))
    if not matches:
        return [("Overview", cleaned)] if cleaned else []

    sections: list[tuple[str, str]] = []
    intro = cleaned[: matches[0].start()].strip()
    if intro:
        sections.append(("Overview", intro))

    parent_h2 = ""
    for idx, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        body = cleaned[start:end].strip()

        if level == 2:
            parent_h2 = title
            section_path = title
        else:
            section_path = f"{parent_h2} > {title}" if parent_h2 else title

        base_name = parent_h2.lower() if level > 2 else title.lower()
        if not body or base_name in SKIP_SECTIONS or title.lower() in SKIP_SECTIONS:
            continue
        sections.append((section_path, body))
    return sections


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Use LangChain's RecursiveCharacterTextSplitter when available, with a safe fallback."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return [c.strip() for c in splitter.split_text(text) if c.strip()]
    except ImportError:
        chunks: list[str] = []
        step = max(1, chunk_size - chunk_overlap)
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(piece)
            if start + chunk_size >= len(text):
                break
            start += step
        return chunks


def _deterministic_chunk_id(city: str, section: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(f"{city.lower()}|{section.lower()}|{chunk_index}|{text[:80]}".encode()).hexdigest()
    slug = re.sub(r"[^a-z0-9]+", "_", city.lower()).strip("_") or "city"
    return f"{slug}_{chunk_index}_{digest[:12]}"


def preprocess_wikivoyage_record(
    record: dict[str, Any],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    min_chunk_chars: int = 60,
) -> list[TextChunk]:
    """Convert a fetched Wikivoyage JSON record into deduplicated, metadata-rich chunks."""
    city = record.get("title") or record.get("requested_title") or "Unknown"
    source_url = record.get("source_url", "")
    source_license = record.get("license", "CC BY-SA 4.0")
    fetched_at = record.get("fetched_at", "")
    extract = record.get("extract", "")

    sections = split_by_sections(extract)
    seen_hashes: set[str] = set()
    chunks: list[TextChunk] = []
    chunk_idx = 0

    for section_name, body in sections:
        pieces = _split_long_text(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            if len(piece) < min_chunk_chars:
                continue
            dedupe_key = hashlib.sha1(piece.lower().encode("utf-8")).hexdigest()
            if dedupe_key in seen_hashes:
                continue
            seen_hashes.add(dedupe_key)

            contextual_text = f"Destination: {city} | Section: {section_name}\n{piece}"
            metadata = {
                "city": city,
                "city_key": city.lower(),
                "section": section_name,
                "source_url": source_url,
                "source_license": source_license,
                "fetched_at": fetched_at,
                "chunk_index": chunk_idx,
            }
            chunks.append(
                TextChunk(
                    chunk_id=_deterministic_chunk_id(city, section_name, chunk_idx, piece),
                    text=contextual_text,
                    metadata=metadata,
                )
            )
            chunk_idx += 1
    return chunks
