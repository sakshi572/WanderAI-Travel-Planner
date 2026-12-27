"""Page 2: Interactive Folium map (verified coords only), daily budget chart & live FX converter."""

from __future__ import annotations

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import get_settings
from src.data_sources.currency import convert_amount
from src.db.repository import DatabaseRepository

DAY_COLORS = ["blue", "green", "purple", "orange", "darkred", "cadetblue", "pink"]

st.set_page_config(page_title="Trip Map & Budget | WanderAI", page_icon="📍", layout="wide")
st.title("📍 Trip Map & Budget Breakdown")

settings = get_settings()
repo = DatabaseRepository(settings.sqlite_db_path)

active_itinerary = None
active_ver = None

if "last_result" in st.session_state:
    active_itinerary = st.session_state["last_result"].itinerary
    active_ver = st.session_state["last_result"].verification
else:
    saved = repo.list_trips()
    if saved:
        selected_id = st.selectbox(
            "Select a saved trip to inspect",
            options=[t["id"] for t in saved],
            format_func=lambda tid: next(f"#{t['id']} — {t['title']} ({t['destination']})" for t in saved if t["id"] == tid),
        )
        loaded = repo.get_trip(selected_id)
        if loaded:
            active_itinerary = loaded["itinerary"]

if active_itinerary is None:
    st.info("Generate a trip on the **Plan Trip** page or save one first to view its map and budget breakdown.")
else:
    st.subheader(f"{active_itinerary.title} ({active_itinerary.destination})")

    # Collect ONLY real verified coordinates
    points: list[dict] = []
    for day in active_itinerary.days:
        for act in day.activities:
            if act.latitude is not None and act.longitude is not None:
                points.append(
                    {
                        "day": day.day_number,
                        "slot": act.slot,
                        "title": act.title,
                        "lat": act.latitude,
                        "lon": act.longitude,
                        "cost": f"{act.estimated_cost:,.2f} {act.cost_currency}",
                        "source": act.source_type,
                    }
                )

    st.markdown("### Interactive Route Map")
    if points:
        center_lat = sum(p["lat"] for p in points) / len(points)
        center_lon = sum(p["lon"] for p in points) / len(points)
        fmap = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles="OpenStreetMap")

        grouped: dict[int, list[tuple[float, float]]] = {}
        for p in points:
            color = DAY_COLORS[(p["day"] - 1) % len(DAY_COLORS)]
            folium.Marker(
                location=[p["lat"], p["lon"]],
                popup=f"<b>Day {p['day']} ({p['slot']})</b><br>{p['title']}<br>{p['cost']} [{p['source']}]",
                tooltip=f"D{p['day']}: {p['title']}",
                icon=folium.Icon(color=color, icon="info-sign"),
            ).add_to(fmap)
            grouped.setdefault(p["day"], []).append((p["lat"], p["lon"]))

        for day_num, coords in grouped.items():
            if len(coords) >= 2:
                color = DAY_COLORS[(day_num - 1) % len(DAY_COLORS)]
                folium.PolyLine(coords, color=color, weight=3, opacity=0.75).add_to(fmap)

        st_folium(fmap, width=None, height=460, returned_objects=[])
        st.caption("Map tiles © OpenStreetMap contributors (ODbL). Only stops with real coordinates are plotted.")
    else:
        st.warning(
            "No activities in this itinerary carry verified latitude/longitude coordinates. "
            "WanderAI intentionally refuses to plot fake (0, 0) or guessed map pins."
        )

    st.divider()
    st.markdown("### Daily Cost Breakdown")
    cost_rows = [
        {
            "Day": f"Day {d.day_number}",
            "Estimated Cost": round(sum(a.estimated_cost for a in d.activities), 2),
            "Activities": len(d.activities),
        }
        for d in active_itinerary.days
    ]
    df = pd.DataFrame(cost_rows)
    st.bar_chart(df.set_index("Day")["Estimated Cost"])
    st.dataframe(df, use_container_width=True, hide_index=True)

st.divider()
st.markdown("### Live Currency Converter (Frankfurter API)")
c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
amount = c1.number_input("Amount", min_value=0.0, value=float(active_ver.total_estimated_cost) if active_ver else 10000.0)
base_curr = c2.selectbox("From", options=["INR", "USD", "EUR", "GBP", "JPY", "SGD", "THB"], index=0)
target_curr = c3.selectbox("To", options=["USD", "EUR", "GBP", "INR", "JPY", "SGD", "THB"], index=0)
if c4.button("Convert", use_container_width=True):
    fx = convert_amount(amount, base_curr, target_curr, settings, repo=repo)
    if fx.get("converted_amount") is not None:
        stale_note = " (cached/stale)" if fx.get("is_stale") else ""
        st.success(
            f"**{amount:,.2f} {base_curr} = {fx['converted_amount']:,.2f} {target_curr}** "
            f"(rate: {fx['rate']}, date: {fx.get('date') or 'today'}){stale_note}"
        )
    else:
        st.error(fx.get("warning", "Exchange rate unavailable."))
