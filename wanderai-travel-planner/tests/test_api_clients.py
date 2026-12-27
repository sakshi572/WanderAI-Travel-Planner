"""Mocked HTTP tests for Wikivoyage, Open-Meteo, OSM Overpass, and Frankfurter clients."""

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import requests

from src.config import Settings
from src.data_sources.currency import convert_amount, get_exchange_rate
from src.data_sources.open_meteo import geocode_city, get_daily_forecast
from src.data_sources.osm_client import fetch_nearby_pois
from src.data_sources.wikivoyage import fetch_wikivoyage_page
from src.db.repository import DatabaseRepository


def _mock_response(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def _tmp_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "data" / "chroma_db",
        sqlite_db_path=tmp_path / "data" / "wanderai.db",
        wikivoyage_request_delay_seconds=0.0,
        nominatim_request_delay_seconds=0.0,
    )


def test_wikivoyage_fetch_and_local_cache(tmp_path: Path):
    settings = _tmp_settings(tmp_path)
    session = MagicMock()
    session.get.return_value = _mock_response(
        {
            "query": {
                "pages": [
                    {
                        "pageid": 123,
                        "title": "Jaipur",
                        "fullurl": "https://en.wikivoyage.org/wiki/Jaipur",
                        "extract": "== See ==\nHawa Mahal is famous for its latticework windows.",
                    }
                ]
            }
        }
    )
    first = fetch_wikivoyage_page("Jaipur", settings, session=session)
    assert first["from_cache"] is False
    assert first["title"] == "Jaipur"

    second = fetch_wikivoyage_page("Jaipur", settings, session=session)
    assert second["from_cache"] is True
    assert session.get.call_count == 1


def test_open_meteo_horizon_and_forecast(tmp_path: Path):
    settings = _tmp_settings(tmp_path)
    repo = DatabaseRepository(settings.sqlite_db_path)

    far_future = get_daily_forecast(
        26.9, 75.8, date(2027, 6, 1), 3, settings, repo=repo, today=date(2026, 12, 27)
    )
    assert far_future["days"] == []
    assert "no synthetic forecast" in far_future["note"].lower()

    session = MagicMock()
    session.get.return_value = _mock_response(
        {
            "results": [
                {
                    "name": "Jaipur",
                    "country": "India",
                    "country_code": "IN",
                    "latitude": 26.9196,
                    "longitude": 75.7878,
                    "timezone": "Asia/Kolkata",
                }
            ]
        }
    )
    geo = geocode_city("Jaipur", settings, repo=repo, session=session)
    assert geo is not None and geo["country_code"] == "IN"

    session.get.return_value = _mock_response(
        {
            "daily": {
                "time": ["2026-12-28"],
                "weather_code": [0],
                "temperature_2m_max": [24.0],
                "temperature_2m_min": [11.0],
                "precipitation_probability_max": [5],
            }
        }
    )
    fc = get_daily_forecast(
        26.9196,
        75.7878,
        date(2026, 12, 28),
        1,
        settings,
        repo=repo,
        today=date(2026, 12, 27),
        session=session,
    )
    assert len(fc["days"]) == 1
    assert fc["days"][0]["condition"] == "Clear sky"


def test_overpass_parses_nodes_and_ways(tmp_path: Path):
    settings = _tmp_settings(tmp_path)
    repo = DatabaseRepository(settings.sqlite_db_path)
    session = MagicMock()
    session.post.return_value = _mock_response(
        {
            "elements": [
                {"type": "node", "id": 1, "lat": 26.9239, "lon": 75.8267, "tags": {"name": "Hawa Mahal", "tourism": "attraction"}},
                {"type": "way", "id": 2, "center": {"lat": 26.9258, "lon": 75.8236}, "tags": {"name": "City Palace", "tourism": "museum"}},
                {"type": "node", "id": 3, "lat": 26.9, "lon": 75.8, "tags": {"tourism": "attraction"}},  # unnamed skipped
            ]
        }
    )
    res = fetch_nearby_pois(26.92, 75.82, settings, repo=repo, session=session, retry_delay_seconds=0.0)
    assert len(res["pois"]) == 2
    assert res["pois"][0]["name"] == "Hawa Mahal"
    assert res["pois"][1]["latitude"] == 26.9258


def test_currency_never_fabricates_rate_on_failure(tmp_path: Path):
    settings = _tmp_settings(tmp_path)
    repo = DatabaseRepository(settings.sqlite_db_path)

    same = get_exchange_rate("INR", "INR", settings, repo=repo)
    assert same["rate"] == 1.0

    failing = MagicMock()
    failing.get.side_effect = requests.ConnectionError("offline")
    res = convert_amount(1000, "INR", "USD", settings, repo=repo, session=failing)
    assert res["rate"] is None
    assert res["converted_amount"] is None
    assert "No invented rate" in res["warning"]
