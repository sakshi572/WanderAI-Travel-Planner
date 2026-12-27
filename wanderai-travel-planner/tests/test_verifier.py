"""Unit tests for the deterministic Python budget, duplicate, grounding, and weather verifier."""

from src.agent.verifier import verify_itinerary
from src.schemas import ActivityPlan, DayPlan, ItineraryPlan


def test_verifier_recomputes_costs_and_flags_overbudget_duplicate_and_rain():
    itin = ItineraryPlan(
        title="Jaipur Weekend",
        destination="Jaipur",
        days=[
            DayPlan(
                day_number=1,
                date_str="2026-12-29",
                daily_cost_estimate=100.0,  # intentionally wrong LLM math
                activities=[
                    ActivityPlan(
                        slot="morning",
                        title="Amber Fort",
                        description="Hilltop fort visit.",
                        estimated_cost=600.0,
                        cost_currency="INR",
                        is_outdoor=True,
                        source_type="wikivoyage_rag",
                        source_ref="See > Forts",
                        latitude=26.9855,
                        longitude=75.8513,
                    ),
                    ActivityPlan(
                        slot="afternoon",
                        title="Amber Fort",  # duplicate
                        description="Repeated stop.",
                        estimated_cost=500.0,
                        cost_currency="INR",
                        is_outdoor=False,
                        source_type="estimated_llm",
                    ),
                ],
            )
        ],
    )
    report = verify_itinerary(
        itin,
        budget_limit=1000.0,
        budget_currency="INR",
        weather_days=[{"date": "2026-12-29", "precip_prob_max": 80}],
    )
    assert report.total_estimated_cost == 1100.0
    assert itin.days[0].daily_cost_estimate == 1100.0
    assert report.is_within_budget is False
    assert report.budget_variance == 100.0
    assert report.duplicate_activities == ["amber fort"]
    assert report.grounded_activities == 1
    assert report.coordinates_present_count == 1
    codes = {i.code for i in report.issues}
    assert "over_budget" in codes
    assert "duplicate_activity" in codes
    assert "outdoor_rain_risk" in codes


def test_verifier_handles_currency_mismatch_and_clean_budget():
    itin = ItineraryPlan(
        title="Clean Day",
        destination="Kyoto",
        days=[
            DayPlan(
                day_number=1,
                date_str="2026-12-29",
                activities=[
                    ActivityPlan(
                        slot="morning",
                        title="Kiyomizu-dera",
                        description="Temple visit.",
                        estimated_cost=20.0,
                        cost_currency="USD",
                        source_type="osm_poi",
                        source_ref="node/123",
                    )
                ],
            )
        ],
    )
    report = verify_itinerary(itin, budget_limit=100.0, budget_currency="EUR")
    assert report.is_within_budget is True
    assert any(i.code == "currency_mismatch" for i in report.issues)
