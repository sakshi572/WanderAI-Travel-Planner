"""OpenStreetMap Overpass POI client and Nominatim fallback geocoder with policy compliance."""

from __future__ import annotations

import time
from typing import Any

import requests

from src.config import Settings
from src.db.repository import DatabaseRepository

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"


def nominatim_geocode(
    query: str,
    settings: Settings,
    repo: DatabaseRepository | None = None,
    *,
    session: requests.Session | None = None,
) -> dict[str, Any] | None:
    """Fallback geocoder via Nominatim (strictly 1 req/s, identifying User-Agent required)."""
    cache_key = f"nominatim:{query.strip().lower()}"
    if repo is not None:
        cached = repo.get_cache(cache_key)
        if cached:
            return {**cached["payload"], "from_cache": True, "fetched_at": cached["fetched_at"]}

    client = session or requests.Session()
    try:
        resp = client.get(
            NOMINATIM_URL,
            params={"q": query.strip(), "format": "jsonv2", "limit": 1},
            headers=settings.http_headers,
            timeout=settings.http_timeout_seconds,
        )
        resp.raise_for_status()
        hits = resp.json()
    except requests.RequestException:
        if repo is not None:
            stale = repo.get_cache(cache_key, allow_stale=True)
            if stale:
                return {**stale["payload"], "from_cache": True, "is_stale": True}
        return None
    finally:
        if settings.nominatim_request_delay_seconds > 0:
            time.sleep(settings.nominatim_request_delay_seconds)

    if not hits:
        return None
    top = hits[0]
    payload = {
        "name": top.get("display_name", query),
        "latitude": float(top["lat"]),
        "longitude": float(top["lon"]),
        "source": "osm_nominatim",
    }
    if repo is not None:
        repo.set_cache(cache_key, "osm_nominatim", payload, ttl_hours=settings.osm_cache_ttl_hours)
    return {**payload, "from_cache": False, "is_stale": False}


def fetch_nearby_pois(
    latitude: float,
    longitude: float,
    settings: Settings,
    repo: DatabaseRepository | None = None,
    *,
    radius_m: int = 5000,
    limit: int = 18,
    max_retries: int = 2,
    retry_delay_seconds: float = 2.0,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch named attractions, museums, parks, and dining POIs from Overpass API."""
    cache_key = f"overpass:{latitude:.3f}:{longitude:.3f}:{radius_m}:{limit}"
    if repo is not None:
        cached = repo.get_cache(cache_key)
        if cached:
            return {**cached["payload"], "from_cache": True, "fetched_at": cached["fetched_at"]}

    query = f"""
    [out:json][timeout:20];
    (
      node["tourism"~"attraction|museum|viewpoint|gallery"](around:{radius_m},{latitude},{longitude});
      way["tourism"~"attraction|museum|viewpoint|gallery"](around:{radius_m},{latitude},{longitude});
      node["leisure"="park"]["name"](around:{radius_m},{latitude},{longitude});
      node["amenity"~"restaurant|cafe"]["name"](around:{min(radius_m, 3000)},{latitude},{longitude});
    );
    out center {limit * 3};
    """

    client = session or requests.Session()
    resp: requests.Response | None = None
    last_error: str = ""
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(
                OVERPASS_URL,
                data={"data": query},
                headers=settings.http_headers,
                timeout=max(settings.http_timeout_seconds, 30),
            )
            if resp.status_code not in {406, 429, 504}:
                resp.raise_for_status()
                break
            last_error = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last_error = str(exc)
            resp = None
        if attempt < max_retries and retry_delay_seconds > 0:
            time.sleep(retry_delay_seconds * (attempt + 1))

    if resp is None or resp.status_code >= 400:
        if repo is not None:
            stale = repo.get_cache(cache_key, allow_stale=True)
            if stale:
                return {
                    **stale["payload"],
                    "from_cache": True,
                    "is_stale": True,
                    "fetched_at": stale["fetched_at"],
                    "note": f"Using cached Overpass POIs from {stale['fetched_at']} ({last_error}).",
                }
        return {
            "pois": [],
            "note": f"Overpass POI lookup unavailable ({last_error}). © OpenStreetMap contributors.",
            "source": "osm_overpass",
            "from_cache": False,
            "is_stale": False,
        }

    raw_elements = resp.json().get("elements", [])
    seen: set[str] = set()
    pois: list[dict[str, Any]] = []
    for el in raw_elements:
        tags = el.get("tags") or {}
        name = (tags.get("name") or "").strip()
        if not name or name.lower() in seen:
            continue
        lat = el.get("lat") if "lat" in el else (el.get("center") or {}).get("lat")
        lon = el.get("lon") if "lon" in el else (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue
        seen.add(name.lower())
        category = tags.get("tourism") or tags.get("leisure") or tags.get("amenity") or "poi"
        is_outdoor = category in {"park", "viewpoint"}
        pois.append(
            {
                "name": name,
                "category": category,
                "latitude": round(float(lat), 5),
                "longitude": round(float(lon), 5),
                "is_outdoor": is_outdoor,
                "osm_id": f"{el.get('type', 'node')}/{el.get('id', '')}",
                "website": tags.get("website", ""),
                "opening_hours": tags.get("opening_hours", ""),
            }
        )
        if len(pois) >= limit:
            break

    payload = {
        "pois": pois,
        "note": "Map & POI data © OpenStreetMap contributors (ODbL).",
        "source": "osm_overpass",
        "is_stale": False,
    }
    if repo is not None:
        repo.set_cache(cache_key, "osm_overpass", payload, ttl_hours=settings.osm_cache_ttl_hours)
    return {**payload, "from_cache": False}
