"""Export saved or generated itineraries as Markdown or JSON."""

from __future__ import annotations

import json

from src.schemas import ItineraryPlan, VerificationReport


def itinerary_to_json(
    itinerary: ItineraryPlan,
    verification: VerificationReport | None = None,
) -> str:
    payload: dict = {"itinerary": itinerary.model_dump()}
    if verification is not None:
        payload["verification"] = verification.model_dump()
    return json.dumps(payload, indent=2, ensure_ascii=False)


def itinerary_to_markdown(
    itinerary: ItineraryPlan,
    verification: VerificationReport | None = None,
) -> str:
    lines: list[str] = [
        f"# {itinerary.title}",
        "",
        f"**Destination:** {itinerary.destination}",
        "",
    ]
    if itinerary.summary:
        lines.extend([itinerary.summary, ""])

    if verification is not None:
        status = "Within budget" if verification.is_within_budget else "Over budget"
        lines.extend(
            [
                "## Budget Audit",
                f"- **Estimated total:** {verification.total_estimated_cost:.2f} {verification.budget_currency}",
                f"- **Budget limit:** {verification.budget_limit:.2f} {verification.budget_currency}",
                f"- **Status:** {status} ({verification.budget_utilization_pct:.1f}% utilized)",
                f"- **Grounded activities:** {verification.grounded_activities}/{verification.total_activities}",
                "",
            ]
        )

    for day in itinerary.days:
        date_label = f" ({day.date_str})" if day.date_str else ""
        lines.append(f"## Day {day.day_number}{date_label}: {day.theme}")
        if day.weather_summary:
            lines.append(f"*Weather:* {day.weather_summary}")
        lines.append("")
        for act in day.activities:
            tag = f"[{act.source_type}]"
            ref = f" — {act.source_ref}" if act.source_ref else ""
            lines.append(
                f"- **{act.slot.title()} — {act.title}** "
                f"({act.estimated_cost:.2f} {act.cost_currency}) `{tag}`{ref}"
            )
            lines.append(f"  - {act.description}")
        lines.append("")

    if itinerary.budget_tips:
        lines.append("## Budget Tips")
        for tip in itinerary.budget_tips:
            lines.append(f"- {tip}")
        lines.append("")

    if itinerary.packing_tips:
        lines.append("## Packing Tips")
        for tip in itinerary.packing_tips:
            lines.append(f"- {tip}")
        lines.append("")

    lines.extend(
        [
            "---",
            "*Generated locally with WanderAI. Travel guide text © Wikivoyage contributors (CC BY-SA 4.0); "
            "weather data by Open-Meteo.com (CC BY 4.0); map/POI data © OpenStreetMap contributors (ODbL); "
            "exchange rates by Frankfurter.*",
        ]
    )
    return "\n".join(lines)
