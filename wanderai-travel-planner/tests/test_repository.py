"""Unit tests for SQLite persistence, cascade deletes, caching, expenses, and preferences."""

from datetime import date
from pathlib import Path

from src.db.repository import DatabaseRepository
from src.schemas import ActivityPlan, DayPlan, ItineraryPlan, TripRequest


def test_repository_trip_crud_and_cascade(tmp_path: Path):
    repo = DatabaseRepository(tmp_path / "test.db")
    req = TripRequest(
        destination="Kochi",
        start_date=date(2027, 2, 1),
        days=2,
        travelers=2,
        budget_amount=8000.0,
        budget_currency="INR",
        interests=["culture"],
    )
    itin = ItineraryPlan(
        title="Kochi Escape",
        destination="Kochi",
        summary="Two calm days by the backwaters.",
        days=[
            DayPlan(
                day_number=1,
                date_str="2027-02-01",
                theme="Fort Kochi",
                activities=[
                    ActivityPlan(
                        slot="morning",
                        title="Chinese Fishing Nets",
                        description="Walk along the waterfront.",
                        estimated_cost=200.0,
                        cost_currency="INR",
                        source_type="wikivoyage_rag",
                        source_ref="See",
                    )
                ],
            )
        ],
    )
    trip_id = repo.save_trip(req, itin, mode_used="guided", llm_model="llama3.2:3b")
    trips = repo.list_trips()
    assert len(trips) == 1
    assert trips[0]["total_estimated_cost"] == 200.0
    assert trips[0]["activity_count"] == 1

    repo.add_expense(trip_id, "Ferry ticket", 50.0, "INR", category="transport", day_number=1)
    repo.update_trip_notes(trip_id, "Pack umbrella.")

    loaded = repo.get_trip(trip_id)
    assert loaded is not None
    assert loaded["notes"] == "Pack umbrella."
    assert len(loaded["expenses"]) == 1
    assert len(loaded["itinerary"].days[0].activities) == 1

    assert repo.delete_trip(trip_id) is True
    assert repo.get_trip(trip_id) is None


def test_repository_cache_fresh_and_stale(tmp_path: Path):
    repo = DatabaseRepository(tmp_path / "cache.db")
    repo.set_cache("k1", "open_meteo", {"temp": 29}, ttl_hours=1)
    fresh = repo.get_cache("k1")
    assert fresh is not None and fresh["is_stale"] is False
    assert fresh["payload"]["temp"] == 29

    repo.set_cache("k2", "frankfurter", {"rate": 0.012}, ttl_hours=-1)
    assert repo.get_cache("k2") is None
    stale = repo.get_cache("k2", allow_stale=True)
    assert stale is not None and stale["is_stale"] is True


def test_repository_rag_sources_and_prefs(tmp_path: Path):
    repo = DatabaseRepository(tmp_path / "meta.db")
    repo.upsert_rag_source("Jaipur", "Jaipur", "https://en.wikivoyage.org/wiki/Jaipur", 14)
    sources = repo.list_rag_sources()
    assert len(sources) == 1 and sources[0]["chunk_count"] == 14

    repo.set_pref("default_currency", "INR")
    assert repo.get_pref("default_currency") == "INR"
    assert repo.get_pref("missing", "USD") == "USD"
