"""Frankfurter exchange rate client (no API key, public endpoint at api.frankfurter.dev)."""

from __future__ import annotations

from typing import Any

import requests

from src.config import Settings
from src.db.repository import DatabaseRepository

# Frozen v1 endpoint documented at https://frankfurter.dev/v1/ (v2 is also served at /v2/rates).
FRANKFURTER_V1_LATEST = "https://api.frankfurter.dev/v1/latest"


def get_exchange_rate(
    base_currency: str,
    target_currency: str,
    settings: Settings,
    repo: DatabaseRepository | None = None,
    *,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Return exchange rate from base_currency to target_currency, caching in SQLite.

    Never fabricates a rate: if the API fails and no cached rate exists, returns rate=None.
    """
    base = base_currency.strip().upper()
    target = target_currency.strip().upper()
    if base == target:
        return {
            "base": base,
            "target": target,
            "rate": 1.0,
            "date": None,
            "source": "identity",
            "from_cache": False,
            "is_stale": False,
        }

    cache_key = f"frankfurter:{base}:{target}"
    if repo is not None:
        cached = repo.get_cache(cache_key)
        if cached:
            return {**cached["payload"], "from_cache": True, "fetched_at": cached["fetched_at"]}

    client = session or requests.Session()
    try:
        resp = client.get(
            FRANKFURTER_V1_LATEST,
            params={"base": base, "symbols": target},
            headers=settings.http_headers,
            timeout=settings.http_timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        rates = data.get("rates") or {}
        if target not in rates:
            raise ValueError(f"Currency {target} not returned by Frankfurter for base {base}")
        payload = {
            "base": base,
            "target": target,
            "rate": float(rates[target]),
            "date": data.get("date"),
            "source": "frankfurter",
            "is_stale": False,
        }
    except (requests.RequestException, ValueError) as exc:
        if repo is not None:
            stale = repo.get_cache(cache_key, allow_stale=True)
            if stale:
                return {
                    **stale["payload"],
                    "from_cache": True,
                    "is_stale": True,
                    "fetched_at": stale["fetched_at"],
                    "warning": f"Using stale rate cached on {stale['fetched_at']} ({exc}).",
                }
        return {
            "base": base,
            "target": target,
            "rate": None,
            "date": None,
            "source": "frankfurter",
            "from_cache": False,
            "is_stale": False,
            "warning": f"Live exchange rate unavailable ({exc}). No invented rate used.",
        }

    if repo is not None:
        repo.set_cache(cache_key, "frankfurter", payload, ttl_hours=settings.currency_cache_ttl_hours)
    return {**payload, "from_cache": False}


def convert_amount(
    amount: float,
    base_currency: str,
    target_currency: str,
    settings: Settings,
    repo: DatabaseRepository | None = None,
    *,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Convert an amount using get_exchange_rate without fabricating fallback rates."""
    rate_info = get_exchange_rate(
        base_currency, target_currency, settings, repo=repo, session=session
    )
    rate = rate_info.get("rate")
    converted = round(amount * rate, 2) if rate is not None else None
    return {**rate_info, "original_amount": amount, "converted_amount": converted}
