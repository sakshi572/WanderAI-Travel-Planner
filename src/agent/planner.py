"""WanderAI itinerary planner supporting Guided Pipeline Mode, LangChain Agent Mode, and JSON retry."""

from __future__ import annotations

import json
import re
from datetime import timedelta
from typing import Any

import requests
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from src.agent.prompts import SYSTEM_PROMPT, build_generation_prompt, build_refinement_prompt
from src.agent.tools import build_travel_tools
from src.agent.verifier import verify_itinerary
from src.config import Settings
from src.data_sources.open_meteo import geocode_city, get_daily_forecast
from src.data_sources.osm_client import fetch_nearby_pois, nominatim_geocode
from src.db.repository import DatabaseRepository
from src.schemas import ItineraryPlan, PlanningResult, TripRequest

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


def check_ollama_health(settings: Settings) -> dict[str, Any]:
    """Check whether the local Ollama server is reachable and list pulled model names."""
    try:
        resp = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        return {"online": True, "models": models, "error": ""}
    except requests.RequestException as exc:
        return {"online": False, "models": [], "error": str(exc)}


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from raw LLM output (handles markdown fences)."""
    text = raw_text.strip()
    fence = JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Could not locate a valid JSON object in the model response.")


def _parse_itinerary_with_retry(
    llm: Any,
    messages: list[Any],
    *,
    max_retries: int = 1,
) -> ItineraryPlan:
    """Invoke LLM and validate against ItineraryPlan, retrying once with validation feedback."""
    last_error = ""
    working_messages = list(messages)
    for attempt in range(max_retries + 1):
        response = llm.invoke(working_messages)
        content = response.content if hasattr(response, "content") else str(response)
        if isinstance(content, list):
            content = "".join(str(part) for part in content)
        try:
            payload = extract_json_object(content)
            return ItineraryPlan.model_validate(payload)
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            if attempt >= max_retries:
                break
            working_messages.append(AIMessage(content=content))
            working_messages.append(
                HumanMessage(
                    content=(
                        f"Your previous output failed JSON/schema validation:\n{last_error}\n"
                        "Return ONLY a corrected JSON object matching the exact schema."
                    )
                )
            )
    raise ValueError(f"Model failed to produce a valid itinerary JSON after retries: {last_error}")


def _build_chat_llm(settings: Settings, *, temperature: float = 0.2, json_mode: bool = True) -> Any:
    from langchain_ollama import ChatOllama

    kwargs: dict[str, Any] = {
        "model": settings.ollama_llm_model,
        "base_url": settings.ollama_base_url,
        "temperature": temperature,
        "client_kwargs": {"timeout": settings.ollama_timeout_seconds},
    }
    if json_mode:
        kwargs["format"] = "json"
    return ChatOllama(**kwargs)


def _gather_grounded_context(
    request: TripRequest,
    settings: Settings,
    repo: DatabaseRepository,
) -> dict[str, Any]:
    """Fetch geocoding, weather, RAG excerpts, and OSM POIs with full trace logging."""
    trace: list[dict[str, Any]] = []

    geo = geocode_city(request.destination, settings, repo=repo)
    if not geo:
        geo = nominatim_geocode(request.destination, settings, repo=repo)
    trace.append({"step": "geocode", "found": geo is not None, "data": geo or {}})

    weather_days: list[dict[str, Any]] = []
    weather_note = "Location coordinates could not be resolved."
    pois: list[dict[str, Any]] = []

    if geo:
        fc = get_daily_forecast(
            geo["latitude"],
            geo["longitude"],
            request.start_date,
            request.days,
            settings,
            repo=repo,
        )
        weather_days = fc.get("days", [])
        weather_note = fc.get("note", "")
        trace.append(
            {
                "step": "open_meteo_weather",
                "days_returned": len(weather_days),
                "from_cache": fc.get("from_cache", False),
                "note": weather_note,
            }
        )

        poi_res = fetch_nearby_pois(geo["latitude"], geo["longitude"], settings, repo=repo)
        pois = poi_res.get("pois", [])
        trace.append(
            {
                "step": "osm_overpass_pois",
                "poi_count": len(pois),
                "from_cache": poi_res.get("from_cache", False),
                "note": poi_res.get("note", ""),
            }
        )

    rag_query = (
        f"{request.destination} attractions sightseeing food budget "
        f"{' '.join(request.interests)} {request.pace} itinerary"
    )
    rag_chunks: list[dict[str, Any]] = []
    try:
        from src.rag.retriever import retrieve_chunks

        rag_chunks = retrieve_chunks(rag_query, settings, city=request.destination)
        trace.append(
            {
                "step": "chromadb_rag",
                "chunks_retrieved": len(rag_chunks),
                "city_filter": request.destination,
            }
        )
    except Exception as exc:
        trace.append({"step": "chromadb_rag", "chunks_retrieved": 0, "error": str(exc)})

    return {
        "geo": geo,
        "weather_days": weather_days,
        "weather_note": weather_note,
        "pois": pois,
        "rag_chunks": rag_chunks,
        "trace": trace,
    }


def _apply_dates_and_weather(
    itinerary: ItineraryPlan,
    request: TripRequest,
    weather_days: list[dict[str, Any]],
) -> None:
    """Attach exact trip dates and Open-Meteo summaries deterministically."""
    weather_by_date = {str(w.get("date")): w for w in weather_days if w.get("date")}
    for day in itinerary.days:
        expected_date = (request.start_date + timedelta(days=day.day_number - 1)).isoformat()
        day.date_str = expected_date
        w = weather_by_date.get(expected_date)
        if w:
            day.weather_summary = (
                f"{w.get('condition', 'Unknown')} | "
                f"{w.get('temp_min_c', '?')}–{w.get('temp_max_c', '?')}°C | "
                f"Rain chance: {w.get('precip_prob_max', '?')}%"
            )
        elif not day.weather_summary:
            day.weather_summary = "No live forecast available for this date."


def _run_tool_agent_loop(
    request: TripRequest,
    settings: Settings,
    repo: DatabaseRepository,
    max_iterations: int = 4,
) -> tuple[ItineraryPlan, list[dict[str, Any]]]:
    """Run a bounded LangChain tool-calling loop with ChatOllama."""
    tools = build_travel_tools(settings, repo)
    tool_map = {t.name: t for t in tools}
    llm = _build_chat_llm(settings, temperature=0.2, json_mode=False).bind_tools(tools)

    messages: list[Any] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Use the provided tools to gather Wikivoyage excerpts, weather forecast, and OSM POIs, "
                "then output the final itinerary strictly as JSON matching this request:\n"
                f"{request.model_dump_json(indent=2)}"
            )
        ),
    ]
    trace: list[dict[str, Any]] = []
    for _ in range(max_iterations):
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            payload = extract_json_object(str(ai_msg.content))
            return ItineraryPlan.model_validate(payload), trace
        for call in tool_calls:
            t_name = call["name"]
            t_args = call.get("args", {})
            t_fn = tool_map.get(t_name)
            if t_fn is None:
                output = json.dumps({"error": f"Unknown tool: {t_name}"})
            else:
                output = str(t_fn.invoke(t_args))
            trace.append({"step": f"tool:{t_name}", "args": t_args, "preview": output[:240]})
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))

    raise RuntimeError(f"Agent exceeded max_iterations={max_iterations} without returning valid JSON.")


def generate_itinerary(
    request: TripRequest,
    settings: Settings,
    repo: DatabaseRepository,
) -> PlanningResult:
    """Generate and deterministically verify a travel itinerary."""
    fallback_triggered = False
    fallback_reason = ""
    mode_used = request.mode

    context = _gather_grounded_context(request, settings, repo)
    trace = list(context["trace"])
    itinerary: ItineraryPlan | None = None

    if request.mode == "agent":
        try:
            itinerary, agent_trace = _run_tool_agent_loop(request, settings, repo)
            trace.extend(agent_trace)
        except Exception as exc:
            fallback_triggered = True
            fallback_reason = f"Agent mode fell back to Guided Pipeline Mode: {exc}"
            mode_used = "guided"
            trace.append({"step": "agent_fallback", "reason": fallback_reason})

    if itinerary is None:
        llm = _build_chat_llm(settings, temperature=0.2, json_mode=True)
        prompt = build_generation_prompt(
            request=request,
            rag_chunks=context["rag_chunks"],
            weather_days=context["weather_days"],
            weather_note=context["weather_note"],
            pois=context["pois"],
        )
        itinerary = _parse_itinerary_with_retry(
            llm,
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)],
            max_retries=1,
        )

    _apply_dates_and_weather(itinerary, request, context["weather_days"])
    verification = verify_itinerary(
        itinerary,
        budget_limit=request.budget_amount,
        budget_currency=request.budget_currency,
        weather_days=context["weather_days"],
    )

    citations = [
        {
            "city": c.get("city", ""),
            "section": c.get("section", ""),
            "source_url": c.get("source_url", ""),
            "score": c.get("score"),
            "snippet": c.get("text", "")[:220],
        }
        for c in context["rag_chunks"]
    ]
    return PlanningResult(
        itinerary=itinerary,
        verification=verification,
        mode_used=mode_used,
        llm_model=settings.ollama_llm_model,
        citations=citations,
        tool_trace=trace,
        weather_days=context["weather_days"],
        weather_note=context["weather_note"],
        fallback_triggered=fallback_triggered,
        fallback_reason=fallback_reason,
    )


def refine_itinerary(
    request: TripRequest,
    current_itinerary: ItineraryPlan,
    instruction: str,
    settings: Settings,
    *,
    weather_days: list[dict[str, Any]] | None = None,
) -> tuple[ItineraryPlan, Any]:
    """Apply a conversational refinement instruction and re-verify deterministically."""
    llm = _build_chat_llm(settings, temperature=0.2, json_mode=True)
    prompt = build_refinement_prompt(
        request=request,
        current_itinerary=current_itinerary,
        instruction=instruction,
        weather_days=weather_days or [],
    )
    revised = _parse_itinerary_with_retry(
        llm,
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)],
        max_retries=1,
    )
    _apply_dates_and_weather(revised, request, weather_days or [])
    verification = verify_itinerary(
        revised,
        budget_limit=request.budget_amount,
        budget_currency=request.budget_currency,
        weather_days=weather_days or [],
    )
    return revised, verification
