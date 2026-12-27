"""Grounded prompt templates for itinerary generation and conversational refinement."""

from __future__ import annotations

import json
from typing import Any

from src.schemas import ItineraryPlan, TripRequest

SYSTEM_PROMPT = """You are WanderAI, a careful, budget-aware travel planning assistant.

Strict grounding rules:
1. Prefer places, neighborhoods, foods, and tips explicitly present in the provided Wikivoyage RAG excerpts and OpenStreetMap POIs.
2. NEVER invent latitude/longitude coordinates. Only copy coordinates verbatim from the provided OpenStreetMap POI list; otherwise set latitude and longitude to null.
3. For every activity, set source_type honestly:
   - "wikivoyage_rag" if drawn from a Wikivoyage excerpt (put section name in source_ref)
   - "osm_poi" if drawn from the OpenStreetMap POI list (put osm_id or name in source_ref)
   - "estimated_llm" if suggested from general knowledge (always label cost estimates clearly)
4. Use the requested budget_currency consistently for every activity's cost_currency.
5. Keep estimated total costs realistic and within the user's total budget. Do NOT omit costs for meals or stays unless labeled free.
6. If weather forecast indicates rain probability >= 60% on a day, prefer indoor activities (museums, cafes, galleries, markets) or explicitly mark outdoor stops.
7. Return ONLY valid JSON matching the required schema. No markdown prose outside the JSON object."""


SCHEMA_INSTRUCTIONS = """Return a single JSON object matching this exact structure:
{
  "title": "string",
  "destination": "string",
  "summary": "string",
  "days": [
    {
      "day_number": 1,
      "date_str": "YYYY-MM-DD",
      "theme": "string",
      "weather_summary": "string",
      "daily_cost_estimate": 0.0,
      "activities": [
        {
          "slot": "morning|afternoon|evening|meal|stay",
          "title": "string",
          "description": "string",
          "category": "string",
          "latitude": null,
          "longitude": null,
          "estimated_cost": 0.0,
          "cost_currency": "INR",
          "is_outdoor": false,
          "source_type": "wikivoyage_rag|osm_poi|estimated_llm",
          "source_ref": "section heading or osm_id"
        }
      ]
    }
  ],
  "budget_tips": ["string"],
  "packing_tips": ["string"],
  "data_notes": ["string"]
}"""


def build_generation_prompt(
    request: TripRequest,
    rag_chunks: list[dict[str, Any]],
    weather_days: list[dict[str, Any]],
    weather_note: str,
    pois: list[dict[str, Any]],
) -> str:
    """Assemble grounded context into the user prompt for Guided Pipeline Mode."""
    rag_block = (
        "\n\n".join(
            f"[Chunk {i + 1} | {c.get('city')} — {c.get('section')}]\n{c.get('text', '')[:900]}"
            for i, c in enumerate(rag_chunks)
        )
        or "No Wikivoyage RAG excerpts indexed for this destination yet."
    )
    poi_block = (
        json.dumps(pois[:15], indent=2, ensure_ascii=False)
        if pois
        else "[]"
    )
    weather_block = (
        json.dumps(weather_days, indent=2, ensure_ascii=False)
        if weather_days
        else f"No live forecast available. Note: {weather_note}"
    )

    return f"""Plan a {request.days}-day trip matching these user preferences:
{request.model_dump_json(indent=2)}

=== WIKIVOYAGE RAG EXCERPTS (CC BY-SA 4.0) ===
{rag_block}

=== OPEN-METEO WEATHER FORECAST (CC BY 4.0) ===
{weather_block}
Note: {weather_note}

=== OPENSTREETMAP POIs WITH VERIFIED COORDINATES (ODbL) ===
{poi_block}

{SCHEMA_INSTRUCTIONS}"""


def build_refinement_prompt(
    request: TripRequest,
    current_itinerary: ItineraryPlan,
    instruction: str,
    weather_days: list[dict[str, Any]],
) -> str:
    """Prompt to modify an existing itinerary according to a user refinement request."""
    return f"""Revise the existing itinerary below to satisfy the user's change request.
Preserve verified coordinates and source_ref values for activities that stay unchanged.
Keep all cost_currency values equal to {request.budget_currency} and aim to stay under {request.budget_amount:.2f} {request.budget_currency}.

User refinement instruction: {instruction}

Weather forecast context:
{json.dumps(weather_days, indent=2, ensure_ascii=False) if weather_days else "Not available"}

Current itinerary JSON:
{current_itinerary.model_dump_json(indent=2)}

{SCHEMA_INSTRUCTIONS}"""
