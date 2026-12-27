"""Wikivoyage client using the official MediaWiki Action API (CC BY-SA 4.0)."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.config import Settings

WIKIVOYAGE_API_URL = "https://en.wikivoyage.org/w/api.php"
WIKIVOYAGE_LICENSE = "CC BY-SA 4.0"


def _slugify(title: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", title.strip().lower()).strip("_")


def fetch_wikivoyage_page(
    title: str,
    settings: Settings,
    *,
    force_refresh: bool = False,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch a plain-text extract of an English Wikivoyage guide and cache it under data/raw/.

    Note: Legacy Wikimedia XML dumps are deprecated and scheduled to sunset in January 2027
    in favor of MediaWiki Content File Exports. For a curated 15-20 city corpus, the live
    Action API with polite delays and local caching avoids downloading full multi-GB exports.
    """
    settings.ensure_dirs()
    cache_path: Path = settings.raw_data_dir / f"wikivoyage_{_slugify(title)}.json"

    if cache_path.exists() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(cached["fetched_at"])
        age_hours = (datetime.now(timezone.utc) - fetched_at).total_seconds() / 3600.0
        if age_hours <= settings.wikivoyage_cache_ttl_hours:
            cached["from_cache"] = True
            return cached

    client = session or requests.Session()
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "extracts|info",
        "explaintext": "1",
        "inprop": "url",
        "redirects": "1",
        "titles": title,
    }
    try:
        resp = client.get(
            WIKIVOYAGE_API_URL,
            params=params,
            headers=settings.http_headers,
            timeout=settings.http_timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        if cache_path.exists():
            stale = json.loads(cache_path.read_text(encoding="utf-8"))
            stale["from_cache"] = True
            stale["is_stale"] = True
            return stale
        raise

    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        raise ValueError(f"Wikivoyage page not found for title: {title!r}")

    page = pages[0]
    extract = (page.get("extract") or "").strip()
    if not extract:
        raise ValueError(f"Wikivoyage returned empty extract for title: {title!r}")

    resolved_title = page.get("title", title)
    source_url = page.get("fullurl") or f"https://en.wikivoyage.org/wiki/{resolved_title.replace(' ', '_')}"
    record = {
        "requested_title": title,
        "title": resolved_title,
        "pageid": page.get("pageid"),
        "source_url": source_url,
        "license": WIKIVOYAGE_LICENSE,
        "extract": extract,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "from_cache": False,
        "is_stale": False,
    }
    cache_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    if settings.wikivoyage_request_delay_seconds > 0:
        time.sleep(settings.wikivoyage_request_delay_seconds)
    return record
