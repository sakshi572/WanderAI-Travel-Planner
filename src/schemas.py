"""Pydantic v2 data models for trip requests, structured itineraries, and verification reports."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

PaceType = Literal["relaxed", "moderate", "packed"]
SlotType = Literal["morning", "afternoon", "evening", "meal", "stay"]
SourceType = Literal[
    "wikivoyage_rag",
    "osm_poi",
    "open_meteo",
    "estimated_llm",
    "user_added",
]


class TripRequest(BaseModel):
    """User preferences submitted to generate a personalized itinerary."""

    destination: str = Field(..., min_length=2, max_length=120)
    origin: str | None = Field(default=None, max_length=120)
    start_date: date
    days: int = Field(..., ge=1, le=7)
    travelers: int = Field(default=1, ge=1, le=20)
    budget_amount: float = Field(..., gt=0)
    budget_currency: str = Field(default="INR", min_length=3, max_length=3)
    pace: PaceType = "moderate"
    interests: list[str] = Field(default_factory=list)
    dietary_notes: str = Field(default="", max_length=300)
    accessibility_notes: str = Field(default="", max_length=300)
    mode: Literal["guided", "agent"] = "guided"

    @field_validator("destination", "origin")
    @classmethod
    def _strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("budget_currency")
    @classmethod
    def _upper_currency(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("interests")
    @classmethod
    def _clean_interests(cls, values: list[str]) -> list[str]:
        return [v.strip() for v in values if v and v.strip()]


class ActivityPlan(BaseModel):
    """Single scheduled stop, meal, or stay within a day plan."""

    slot: SlotType = "morning"
    title: str = Field(..., min_length=2, max_length=160)
    description: str = Field(..., min_length=3, max_length=800)
    category: str = Field(default="sightseeing", max_length=60)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    estimated_cost: float = Field(default=0.0, ge=0.0)
    cost_currency: str = Field(default="INR", min_length=3, max_length=3)
    is_outdoor: bool = False
    source_type: SourceType = "estimated_llm"
    source_ref: str = Field(default="", max_length=300)

    @field_validator("cost_currency")
    @classmethod
    def _upper_currency(cls, value: str) -> str:
        return value.strip().upper()

    @model_validator(mode="after")
    def _validate_coord_pair(self) -> "ActivityPlan":
        has_lat = self.latitude is not None
        has_lon = self.longitude is not None
        if has_lat != has_lon:
            self.latitude = None
            self.longitude = None
        if self.latitude == 0.0 and self.longitude == 0.0:
            # Never keep placeholder (0, 0) coordinates on a travel map.
            self.latitude = None
            self.longitude = None
        return self


class DayPlan(BaseModel):
    """One day of a generated travel itinerary."""

    day_number: int = Field(..., ge=1, le=7)
    date_str: str = Field(default="")
    theme: str = Field(default="Explore", max_length=160)
    weather_summary: str = Field(default="Forecast not available", max_length=300)
    daily_cost_estimate: float = Field(default=0.0, ge=0.0)
    activities: list[ActivityPlan] = Field(default_factory=list)


class ItineraryPlan(BaseModel):
    """Complete structured itinerary validated before display and persistence."""

    title: str = Field(..., min_length=2, max_length=180)
    destination: str = Field(..., min_length=2, max_length=120)
    summary: str = Field(default="", max_length=1000)
    days: list[DayPlan] = Field(..., min_length=1)
    budget_tips: list[str] = Field(default_factory=list)
    packing_tips: list[str] = Field(default_factory=list)
    data_notes: list[str] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    """Single deterministic warning or check result produced by verifier.py."""

    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    day_number: int | None = None


class VerificationReport(BaseModel):
    """Deterministic Python audit of an LLM-generated itinerary."""

    total_estimated_cost: float
    budget_currency: str
    budget_limit: float
    budget_variance: float
    budget_utilization_pct: float
    is_within_budget: bool
    daily_totals: dict[int, float] = Field(default_factory=dict)
    duplicate_activities: list[str] = Field(default_factory=list)
    total_activities: int = 0
    grounded_activities: int = 0
    grounding_ratio: float = 0.0
    coordinates_present_count: int = 0
    issues: list[VerificationIssue] = Field(default_factory=list)


class PlanningResult(BaseModel):
    """Container bundling the itinerary, audit report, citations, and execution trace."""

    itinerary: ItineraryPlan
    verification: VerificationReport
    mode_used: str
    llm_model: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    weather_days: list[dict[str, Any]] = Field(default_factory=list)
    weather_note: str = ""
    fallback_triggered: bool = False
    fallback_reason: str = ""
