"""Unit tests for Pydantic v2 schemas and coordinate sanitization."""

from datetime import date

import pytest
from pydantic import ValidationError

from src.schemas import ActivityPlan, TripRequest


def test_trip_request_normalizes_currency_and_interests():
    req = TripRequest(
        destination="  Jaipur  ",
        origin="   ",
        start_date=date(2027, 1, 10),
        days=3,
        travelers=2,
        budget_amount=15000,
        budget_currency="inr",
        interests=["food", "  ", "history"],
    )
    assert req.destination == "Jaipur"
    assert req.origin is None
    assert req.budget_currency == "INR"
    assert req.interests == ["food", "history"]


def test_trip_request_rejects_invalid_days_or_budget():
    with pytest.raises(ValidationError):
        TripRequest(
            destination="Goa",
            start_date=date(2027, 1, 10),
            days=10,
            budget_amount=5000,
        )
    with pytest.raises(ValidationError):
        TripRequest(
            destination="Goa",
            start_date=date(2027, 1, 10),
            days=2,
            budget_amount=-100,
        )


def test_activity_drops_partial_or_zero_island_coordinates():
    partial = ActivityPlan(
        slot="morning",
        title="Half coord place",
        description="Only latitude provided.",
        latitude=26.92,
        longitude=None,
    )
    assert partial.latitude is None and partial.longitude is None

    zero_island = ActivityPlan(
        slot="morning",
        title="Placeholder pin",
        description="Fake 0,0 coords must be rejected.",
        latitude=0.0,
        longitude=0.0,
    )
    assert zero_island.latitude is None and zero_island.longitude is None
