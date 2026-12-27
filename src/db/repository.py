"""Parameterized SQLite repository for trips, expenses, API cache, RAG sources, and preferences."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from src.schemas import ActivityPlan, DayPlan, ItineraryPlan, TripRequest

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseRepository:
    """Thin data-access layer wrapping SQLite with foreign-key enforcement."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)

    # ------------------------------------------------------------------
    # Trips & Itineraries
    # ------------------------------------------------------------------
    def save_trip(
        self,
        request: TripRequest,
        itinerary: ItineraryPlan,
        *,
        mode_used: str,
        llm_model: str,
        notes: str = "",
    ) -> int:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trips (
                    title, destination, origin, start_date, days, travelers,
                    budget_amount, budget_currency, pace, interests_json,
                    summary, mode_used, llm_model, notes, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    itinerary.title,
                    itinerary.destination,
                    request.origin,
                    request.start_date.isoformat(),
                    request.days,
                    request.travelers,
                    request.budget_amount,
                    request.budget_currency,
                    request.pace,
                    json.dumps(request.interests),
                    itinerary.summary,
                    mode_used,
                    llm_model,
                    notes,
                    now,
                    now,
                ),
            )
            trip_id = int(cur.lastrowid)
            for day in itinerary.days:
                day_cur = conn.execute(
                    """
                    INSERT INTO itinerary_days (
                        trip_id, day_number, date_str, theme, weather_summary, daily_cost_estimate
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trip_id,
                        day.day_number,
                        day.date_str,
                        day.theme,
                        day.weather_summary,
                        sum(a.estimated_cost for a in day.activities),
                    ),
                )
                day_id = int(day_cur.lastrowid)
                for act in day.activities:
                    conn.execute(
                        """
                        INSERT INTO activities (
                            day_id, slot, title, description, category,
                            latitude, longitude, estimated_cost, cost_currency,
                            is_outdoor, source_type, source_ref
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            day_id,
                            act.slot,
                            act.title,
                            act.description,
                            act.category,
                            act.latitude,
                            act.longitude,
                            act.estimated_cost,
                            act.cost_currency,
                            int(act.is_outdoor),
                            act.source_type,
                            act.source_ref,
                        ),
                    )
        return trip_id

    def list_trips(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    t.*,
                    COALESCE(
                        (SELECT SUM(a.estimated_cost)
                         FROM itinerary_days d
                         JOIN activities a ON a.day_id = d.id
                         WHERE d.trip_id = t.id),
                        0.0
                    ) AS total_estimated_cost,
                    COALESCE(
                        (SELECT COUNT(a.id)
                         FROM itinerary_days d
                         JOIN activities a ON a.day_id = d.id
                         WHERE d.trip_id = t.id),
                        0
                    ) AS activity_count
                FROM trips t
                ORDER BY t.created_at DESC, t.id DESC
                """
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["interests"] = json.loads(item.pop("interests_json", "[]"))
            results.append(item)
        return results

    def get_trip(self, trip_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            trip_row = conn.execute("SELECT * FROM trips WHERE id = ?", (trip_id,)).fetchone()
            if not trip_row:
                return None
            day_rows = conn.execute(
                """
                SELECT * FROM itinerary_days
                WHERE trip_id = ?
                ORDER BY day_number ASC
                """,
                (trip_id,),
            ).fetchall()
            days: list[DayPlan] = []
            for d_row in day_rows:
                act_rows = conn.execute(
                    """
                    SELECT * FROM activities
                    WHERE day_id = ?
                    ORDER BY id ASC
                    """,
                    (d_row["id"],),
                ).fetchall()
                activities = [
                    ActivityPlan(
                        slot=a["slot"],
                        title=a["title"],
                        description=a["description"],
                        category=a["category"],
                        latitude=a["latitude"],
                        longitude=a["longitude"],
                        estimated_cost=a["estimated_cost"],
                        cost_currency=a["cost_currency"],
                        is_outdoor=bool(a["is_outdoor"]),
                        source_type=a["source_type"],
                        source_ref=a["source_ref"],
                    )
                    for a in act_rows
                ]
                days.append(
                    DayPlan(
                        day_number=d_row["day_number"],
                        date_str=d_row["date_str"],
                        theme=d_row["theme"],
                        weather_summary=d_row["weather_summary"],
                        daily_cost_estimate=d_row["daily_cost_estimate"],
                        activities=activities,
                    )
                )

            expense_rows = conn.execute(
                "SELECT * FROM expenses WHERE trip_id = ? ORDER BY id ASC",
                (trip_id,),
            ).fetchall()

        trip = dict(trip_row)
        trip["interests"] = json.loads(trip.pop("interests_json", "[]"))
        trip["itinerary"] = ItineraryPlan(
            title=trip["title"],
            destination=trip["destination"],
            summary=trip["summary"],
            days=days,
        )
        trip["expenses"] = [dict(r) for r in expense_rows]
        return trip

    def update_trip_notes(self, trip_id: int, notes: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE trips SET notes = ?, updated_at = ? WHERE id = ?",
                (notes, utc_now_iso(), trip_id),
            )

    def delete_trip(self, trip_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM trips WHERE id = ?", (trip_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Expenses
    # ------------------------------------------------------------------
    def add_expense(
        self,
        trip_id: int,
        label: str,
        amount: float,
        currency: str,
        *,
        category: str = "misc",
        day_number: int | None = None,
        converted_amount: float | None = None,
        notes: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO expenses (
                    trip_id, day_number, label, category, amount, currency,
                    converted_amount, notes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trip_id,
                    day_number,
                    label.strip(),
                    category.strip(),
                    amount,
                    currency.strip().upper(),
                    converted_amount,
                    notes.strip(),
                    utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def delete_expense(self, expense_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # API Cache (fresh + stale fallback)
    # ------------------------------------------------------------------
    def set_cache(
        self,
        cache_key: str,
        source_name: str,
        payload: Any,
        ttl_hours: int,
    ) -> None:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(hours=ttl_hours)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, source_name, payload_json, fetched_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    source_name = excluded.source_name,
                    payload_json = excluded.payload_json,
                    fetched_at = excluded.fetched_at,
                    expires_at = excluded.expires_at
                """,
                (
                    cache_key,
                    source_name,
                    json.dumps(payload),
                    now.isoformat(timespec="seconds"),
                    expires.isoformat(timespec="seconds"),
                ),
            )

    def get_cache(self, cache_key: str, *, allow_stale: bool = False) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM api_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if not row:
            return None
        expires_at = datetime.fromisoformat(row["expires_at"])
        is_stale = datetime.now(timezone.utc) > expires_at
        if is_stale and not allow_stale:
            return None
        return {
            "payload": json.loads(row["payload_json"]),
            "fetched_at": row["fetched_at"],
            "expires_at": row["expires_at"],
            "is_stale": is_stale,
            "source_name": row["source_name"],
        }

    # ------------------------------------------------------------------
    # RAG Source Metadata
    # ------------------------------------------------------------------
    def upsert_rag_source(
        self,
        page_title: str,
        city: str,
        source_url: str,
        chunk_count: int,
        status: str = "indexed",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rag_sources (page_title, city, source_url, chunk_count, fetched_at, status)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(page_title) DO UPDATE SET
                    city = excluded.city,
                    source_url = excluded.source_url,
                    chunk_count = excluded.chunk_count,
                    fetched_at = excluded.fetched_at,
                    status = excluded.status
                """,
                (page_title, city, source_url, chunk_count, utc_now_iso(), status),
            )

    def list_rag_sources(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM rag_sources ORDER BY city ASC").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # User Preferences
    # ------------------------------------------------------------------
    def set_pref(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_prefs (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    def get_pref(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute("SELECT value_json FROM user_prefs WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value_json"]) if row else default
