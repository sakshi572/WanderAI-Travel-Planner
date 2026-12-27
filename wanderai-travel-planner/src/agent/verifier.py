"""Deterministic Python verifier for LLM-generated itineraries.

Performs all budget arithmetic, duplicate detection, grounding coverage, coordinate
checks, and rain/outdoor scheduling warnings outside the language model.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.schemas import ItineraryPlan, VerificationIssue, VerificationReport

RAIN_WARNING_THRESHOLD_PCT = 60


def verify_itinerary(
    itinerary: ItineraryPlan,
    budget_limit: float,
    budget_currency: str,
    *,
    weather_days: list[dict[str, Any]] | None = None,
) -> VerificationReport:
    """Audit an itinerary deterministically and recompute all daily/total costs."""
    target_currency = budget_currency.strip().upper()
    weather_by_date = {str(w.get("date")): w for w in (weather_days or []) if w.get("date")}

    daily_totals: dict[int, float] = {}
    issues: list[VerificationIssue] = []
    title_counts: Counter[str] = Counter()

    total_activities = 0
    grounded_activities = 0
    coordinates_present = 0
    currency_mismatch_found = False

    for day in itinerary.days:
        day_sum = 0.0
        for act in day.activities:
            total_activities += 1
            if act.source_type in {"wikivoyage_rag", "osm_poi", "open_meteo"}:
                grounded_activities += 1
            if act.latitude is not None and act.longitude is not None:
                coordinates_present += 1

            norm_title = act.title.strip().lower()
            if norm_title:
                title_counts[norm_title] += 1

            if act.cost_currency.upper() != target_currency:
                currency_mismatch_found = True
                issues.append(
                    VerificationIssue(
                        severity="warning",
                        code="currency_mismatch",
                        message=(
                            f"Activity '{act.title}' uses {act.cost_currency} instead of {target_currency}; "
                            "budget sum treats amounts as un-converted."
                        ),
                        day_number=day.day_number,
                    )
                )
            day_sum += float(act.estimated_cost)

            w_info = weather_by_date.get(day.date_str)
            precip = w_info.get("precip_prob_max") if w_info else None
            if act.is_outdoor and precip is not None and precip >= RAIN_WARNING_THRESHOLD_PCT:
                issues.append(
                    VerificationIssue(
                        severity="warning",
                        code="outdoor_rain_risk",
                        message=(
                            f"'{act.title}' is marked outdoor on Day {day.day_number} ({day.date_str}) "
                            f"when rain probability reaches {precip}%."
                        ),
                        day_number=day.day_number,
                    )
                )

        rounded_day_sum = round(day_sum, 2)
        daily_totals[day.day_number] = rounded_day_sum
        if abs(day.daily_cost_estimate - rounded_day_sum) > 0.01:
            day.daily_cost_estimate = rounded_day_sum

    total_estimated = round(sum(daily_totals.values()), 2)
    budget_variance = round(total_estimated - budget_limit, 2)
    utilization_pct = round((total_estimated / budget_limit) * 100.0, 1) if budget_limit > 0 else 0.0
    is_within_budget = total_estimated <= budget_limit

    if not is_within_budget:
        issues.append(
            VerificationIssue(
                severity="error",
                code="over_budget",
                message=(
                    f"Estimated total ({total_estimated:.2f} {target_currency}) exceeds "
                    f"budget ({budget_limit:.2f} {target_currency}) by {budget_variance:.2f} {target_currency}."
                ),
            )
        )
    elif utilization_pct > 95.0:
        issues.append(
            VerificationIssue(
                severity="info",
                code="tight_budget",
                message=(
                    f"Budget utilization is {utilization_pct:.1f}% — little buffer left for "
                    "unexpected local transport or entry fees."
                ),
            )
        )

    duplicates = sorted(name for name, count in title_counts.items() if count > 1)
    if duplicates:
        issues.append(
            VerificationIssue(
                severity="warning",
                code="duplicate_activity",
                message=f"Duplicate activity titles detected across itinerary: {', '.join(duplicates)}.",
            )
        )

    if total_activities == 0:
        issues.append(
            VerificationIssue(
                severity="error",
                code="empty_itinerary",
                message="No activities were generated.",
            )
        )

    grounding_ratio = round(grounded_activities / total_activities, 3) if total_activities else 0.0
    if total_activities and grounding_ratio < 0.5:
        issues.append(
            VerificationIssue(
                severity="warning",
                code="low_grounding",
                message=(
                    f"Only {grounded_activities}/{total_activities} activities cite Wikivoyage RAG or OSM POIs. "
                    "Treat ungrounded items as rough LLM estimates."
                ),
            )
        )

    if currency_mismatch_found:
        issues.append(
            VerificationIssue(
                severity="info",
                code="currency_audit_note",
                message="Convert all activity costs to one currency before relying on the total sum.",
            )
        )

    return VerificationReport(
        total_estimated_cost=total_estimated,
        budget_currency=target_currency,
        budget_limit=round(budget_limit, 2),
        budget_variance=budget_variance,
        budget_utilization_pct=utilization_pct,
        is_within_budget=is_within_budget,
        daily_totals=daily_totals,
        duplicate_activities=duplicates,
        total_activities=total_activities,
        grounded_activities=grounded_activities,
        grounding_ratio=grounding_ratio,
        coordinates_present_count=coordinates_present,
        issues=issues,
    )
