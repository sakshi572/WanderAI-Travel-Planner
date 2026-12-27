"""LangChain @tool wrappers over WanderAI RAG retrieval, weather, OSM POIs, FX, and budget math."""

from __future__ import annotations

import json
from datetime import date

from langchain_core.tools import tool

from src.config import Settings
from src.data_sources.currency import convert_amount
from src.data_sources.open_meteo import geocode_city, get_daily_forecast
from src.data_sources.osm_client import fetch_nearby_pois
from src.db.repository import DatabaseRepository


def build_travel_tools(settings: Settings, repo: DatabaseRepository) -> list:
    """Create LangChain tools bound to the active settings and SQLite repository."""

    @tool
    def search_travel_guide(query: str, city: str) -> str:
        """Search indexed Wikivoyage travel guides for a destination and return grounded excerpts."""
        try:
            from src.rag.retriever import retrieve_chunks

            chunks = retrieve_chunks(query, settings, city=city, top_k=settings.rag_top_k)
            return json.dumps(chunks, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"error": str(exc), "chunks": []})

    @tool
    def get_weather_forecast(city: str, start_date_iso: str, days: int) -> str:
        """Geocode a city via Open-Meteo and fetch daily weather forecast (max ~16 days ahead)."""
        geo = geocode_city(city, settings, repo=repo)
        if not geo:
            return json.dumps({"error": f"Could not geocode city '{city}'", "days": []})
        fc = get_daily_forecast(
            geo["latitude"],
            geo["longitude"],
            date.fromisoformat(start_date_iso),
            days,
            settings,
            repo=repo,
        )
        return json.dumps({"location": geo, **fc}, ensure_ascii=False)

    @tool
    def find_nearby_pois(latitude: float, longitude: float, radius_m: int = 5000) -> str:
        """Query OpenStreetMap Overpass API for named attractions, museums, parks, and dining POIs."""
        res = fetch_nearby_pois(latitude, longitude, settings, repo=repo, radius_m=radius_m)
        return json.dumps(res, ensure_ascii=False)

    @tool
    def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
        """Convert money between currencies using live Frankfurter central bank reference rates."""
        res = convert_amount(amount, from_currency, to_currency, settings, repo=repo)
        return json.dumps(res, ensure_ascii=False)

    @tool
    def check_budget_sum(costs: list[float], budget_limit: float) -> str:
        """Deterministically sum activity cost estimates and report variance against budget_limit."""
        total = round(sum(float(c) for c in costs), 2)
        variance = round(total - float(budget_limit), 2)
        return json.dumps(
            {
                "total": total,
                "budget_limit": float(budget_limit),
                "variance": variance,
                "within_budget": total <= float(budget_limit),
            }
        )

    return [
        search_travel_guide,
        get_weather_forecast,
        find_nearby_pois,
        convert_currency,
        check_budget_sum,
    ]
