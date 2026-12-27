"""Open-Meteo geocoding and daily weather forecast client (no API key, CC BY 4.0)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import requests

from src.config import Settings
from src.db.repository import DatabaseRepository

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def geocode_city(
    city: str,
    settings: Settings,
    repo: DatabaseRepository | None = None,
    *,
    session: requests.Session | None = None,
) -> dict[str, Any] | None:
    """Resolve a city name to coordinates using Open-Meteo's GeoNames-backed geocoder."""
    cache_key = f"open_meteo_geo:{city.strip().lower()}"
    if repo is not None:
        cached = repo.get_cache(cache_key)
        if cached:
            return {**cached["payload"], "from_cache": True, "fetched_at": cached["fetched_at"]}

    client = session or requests.Session()
    try:
        resp = client.get(
            GEOCODING_URL,
            params={"name": city.strip(), "count": 1, "language": "en", "format": "json"},
            headers=settings.http_headers,
            timeout=settings.http_timeout_seconds,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except requests.RequestException:
        if repo is not None:
            stale = repo.get_cache(cache_key, allow_stale=True)
            if stale:
                return {
                    **stale["payload"],
                    "from_cache": True,
                    "is_stale": True,
                    "fetched_at": stale["fetched_at"],
                }
        return None

    if not results:
        return None

    top = results[0]
    payload = {
        "name": top.get("name", city),
        "country": top.get("country", ""),
        "country_code": top.get("country_code", ""),
        "latitude": float(top["latitude"]),
        "longitude": float(top["longitude"]),
        "timezone": top.get("timezone", "auto"),
        "source": "open_meteo_geocoding",
    }
    if repo is not None:
        repo.set_cache(cache_key, "open_meteo", payload, ttl_hours=settings.osm_cache_ttl_hours)
    return {**payload, "from_cache": False, "is_stale": False}


def get_daily_forecast(
    latitude: float,
    longitude: float,
    start_date: date,
    days: int,
    settings: Settings,
    repo: DatabaseRepository | None = None,
    *,
    today: date | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch daily forecast within Open-Meteo's ~16-day horizon without inventing future weather."""
    ref_today = today or date.today()
    end_date = start_date + timedelta(days=days - 1)
    max_horizon = ref_today + timedelta(days=15)

    if end_date < ref_today or start_date > max_horizon:
        return {
            "days": [],
            "note": (
                f"Live Open-Meteo forecast is only available between {ref_today.isoformat()} "
                f"and {max_horizon.isoformat()}. Weather for {start_date.isoformat()} to "
                f"{end_date.isoformat()} is not available (no synthetic forecast generated)."
            ),
            "source": "open_meteo",
            "from_cache": False,
            "is_stale": False,
        }

    req_start = max(start_date, ref_today)
    req_end = min(end_date, max_horizon)
    cache_key = (
        f"open_meteo_fc:{latitude:.3f}:{longitude:.3f}:{req_start.isoformat()}:{req_end.isoformat()}"
    )
    if repo is not None:
        cached = repo.get_cache(cache_key)
        if cached:
            return {**cached["payload"], "from_cache": True, "fetched_at": cached["fetched_at"]}

    client = session or requests.Session()
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "auto",
        "start_date": req_start.isoformat(),
        "end_date": req_end.isoformat(),
    }
    try:
        resp = client.get(
            FORECAST_URL,
            params=params,
            headers=settings.http_headers,
            timeout=settings.http_timeout_seconds,
        )
        resp.raise_for_status()
        raw = resp.json()
    except requests.RequestException as exc:
        if repo is not None:
            stale = repo.get_cache(cache_key, allow_stale=True)
            if stale:
                return {
                    **stale["payload"],
                    "from_cache": True,
                    "is_stale": True,
                    "fetched_at": stale["fetched_at"],
                    "note": f"Using cached Open-Meteo forecast from {stale['fetched_at']} (live request failed).",
                }
        return {
            "days": [],
            "note": f"Live Open-Meteo request failed: {exc}",
            "source": "open_meteo",
            "from_cache": False,
            "is_stale": False,
        }

    daily = raw.get("daily", {})
    dates = daily.get("time", [])
    codes = daily.get("weather_code", [])
    t_max = daily.get("temperature_2m_max", [])
    t_min = daily.get("temperature_2m_min", [])
    precip = daily.get("precipitation_probability_max", [])

    day_items: list[dict[str, Any]] = []
    for idx, dt in enumerate(dates):
        code = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else -1
        cond = WMO_WEATHER_CODES.get(code, f"Weather code {code}" if code >= 0 else "Unknown")
        day_items.append(
            {
                "date": dt,
                "condition": cond,
                "weather_code": code,
                "temp_max_c": t_max[idx] if idx < len(t_max) else None,
                "temp_min_c": t_min[idx] if idx < len(t_min) else None,
                "precip_prob_max": precip[idx] if idx < len(precip) else None,
            }
        )

    note = "Weather data by Open-Meteo.com (CC BY 4.0)."
    if req_end < end_date:
        note += f" Forecast only available through {req_end.isoformat()}; later trip days have no live forecast."

    payload = {
        "days": day_items,
        "note": note,
        "source": "open_meteo",
        "is_stale": False,
    }
    if repo is not None:
        repo.set_cache(cache_key, "open_meteo", payload, ttl_hours=settings.weather_cache_ttl_hours)
    return {**payload, "from_cache": False}
