"""Page 1: Generate, inspect, refine, verify, and save day-by-day travel itineraries."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from src.agent.planner import check_ollama_health, generate_itinerary, refine_itinerary
from src.config import get_settings
from src.db.repository import DatabaseRepository
from src.export import itinerary_to_json, itinerary_to_markdown
from src.schemas import TripRequest

st.set_page_config(page_title="Plan Trip | WanderAI", page_icon="🗺️", layout="wide")
st.title("🗺️ Plan a Trip")

settings = get_settings()
repo = DatabaseRepository(settings.sqlite_db_path)
health = check_ollama_health(settings)

if not health["online"]:
    st.warning(
        "Local Ollama server is not reachable. Start Ollama before generating itineraries. "
        f"Expected endpoint: `{settings.ollama_base_url}`"
    )

with st.form("trip_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        destination = st.text_input("Destination", value="Jaipur", placeholder="e.g., Jaipur, Kyoto, Paris")
        origin = st.text_input("Origin (optional)", value="")
        start_date = st.date_input("Start Date", value=date.today() + timedelta(days=2))
    with c2:
        days = st.slider("Number of Days", min_value=1, max_value=7, value=3)
        travelers = st.number_input("Travelers", min_value=1, max_value=20, value=2)
        pace = st.selectbox("Pace", options=["relaxed", "moderate", "packed"], index=1)
    with c3:
        budget_amount = st.number_input("Total Budget", min_value=100.0, value=15000.0, step=500.0)
        budget_currency = st.selectbox("Currency", options=["INR", "USD", "EUR", "GBP", "JPY", "SGD", "THB"], index=0)
        mode = st.radio(
            "Planning Mode",
            options=["guided", "agent"],
            format_func=lambda m: "Guided Pipeline (reliable default)" if m == "guided" else "Agent Mode (tool-calling w/ fallback)",
            horizontal=False,
        )

    interests = st.multiselect(
        "Interests",
        options=["culture", "history", "food", "nature", "architecture", "shopping", "nightlife", "family", "museums"],
        default=["culture", "food"],
    )
    n1, n2 = st.columns(2)
    dietary_notes = n1.text_input("Dietary notes (optional)", placeholder="e.g., vegetarian")
    accessibility_notes = n2.text_input("Accessibility notes (optional)", placeholder="e.g., step-free routes")
    submitted = st.form_submit_button("Generate Itinerary", type="primary", use_container_width=True)

if submitted:
    if not health["online"]:
        st.error("Cannot generate right now because Ollama is offline.")
    else:
        req = TripRequest(
            destination=destination,
            origin=origin or None,
            start_date=start_date,
            days=int(days),
            travelers=int(travelers),
            budget_amount=float(budget_amount),
            budget_currency=budget_currency,
            pace=pace,
            interests=interests,
            dietary_notes=dietary_notes,
            accessibility_notes=accessibility_notes,
            mode=mode,
        )
        with st.spinner("Retrieving Wikivoyage context, checking weather & POIs, and generating with local Llama 3.2..."):
            try:
                result = generate_itinerary(req, settings, repo)
                st.session_state["last_request"] = req
                st.session_state["last_result"] = result
                st.success("Itinerary generated and verified!")
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

result = st.session_state.get("last_result")
last_req = st.session_state.get("last_request")

if result is not None and last_req is not None:
    itin = result.itinerary
    ver = result.verification

    if result.fallback_triggered:
        st.warning(result.fallback_reason)

    st.divider()
    st.subheader(itin.title)
    if itin.summary:
        st.write(itin.summary)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimated Total", f"{ver.total_estimated_cost:,.2f} {ver.budget_currency}")
    m2.metric("Budget Limit", f"{ver.budget_limit:,.2f} {ver.budget_currency}")
    m3.metric("Budget Used", f"{ver.budget_utilization_pct:.1f}%")
    m4.metric("Grounded Stops", f"{ver.grounded_activities}/{ver.total_activities}")

    if ver.issues:
        with st.expander(f"Verification Checks ({len(ver.issues)} items)", expanded=not ver.is_within_budget):
            for issue in ver.issues:
                prefix = {"error": "ERROR", "warning": "WARNING", "info": "INFO"}[issue.severity]
                st.write(f"**[{prefix}]** `{issue.code}` — {issue.message}")

    if result.weather_note:
        st.caption(f"Weather note: {result.weather_note}")

    for day in itin.days:
        with st.container(border=True):
            st.markdown(
                f"### Day {day.day_number} ({day.date_str}) — {day.theme}  \n"
                f"**Estimated:** {day.daily_cost_estimate:,.2f} {ver.budget_currency} · **Weather:** {day.weather_summary}"
            )
            for act in day.activities:
                badge = f"`{act.source_type}`"
                ref = f" · _{act.source_ref}_" if act.source_ref else ""
                outdoor = " · Outdoor" if act.is_outdoor else ""
                coords = (
                    f" · 📍 {act.latitude:.4f}, {act.longitude:.4f}"
                    if act.latitude is not None and act.longitude is not None
                    else ""
                )
                st.markdown(
                    f"- **{act.slot.title()} — {act.title}** ({act.estimated_cost:,.2f} {act.cost_currency}) "
                    f"{badge}{ref}{outdoor}{coords}\n  \n  {act.description}"
                )

    c_save, c_md, c_json = st.columns(3)
    if c_save.button("Save Trip to SQLite", use_container_width=True):
        trip_id = repo.save_trip(
            last_req,
            itin,
            mode_used=result.mode_used,
            llm_model=result.llm_model,
        )
        st.success(f"Saved trip #{trip_id} to SQLite!")
    c_md.download_button(
        "Download Markdown",
        data=itinerary_to_markdown(itin, ver),
        file_name=f"wanderai_{itin.destination.lower().replace(' ', '_')}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    c_json.download_button(
        "Download JSON",
        data=itinerary_to_json(itin, ver),
        file_name=f"wanderai_{itin.destination.lower().replace(' ', '_')}.json",
        mime="application/json",
        use_container_width=True,
    )

    with st.expander("Refine This Itinerary"):
        instruction = st.text_input(
            "What would you like to change?",
            placeholder="e.g., Make Day 2 cheaper and replace outdoor stops with indoor museums",
        )
        if st.button("Apply Refinement") and instruction.strip():
            with st.spinner("Refining itinerary and re-running deterministic verifier..."):
                try:
                    revised, new_ver = refine_itinerary(
                        last_req,
                        itin,
                        instruction.strip(),
                        settings,
                        weather_days=result.weather_days,
                    )
                    result.itinerary = revised
                    result.verification = new_ver
                    st.session_state["last_result"] = result
                    st.rerun()
                except Exception as exc:
                    st.error(f"Refinement failed: {exc}")

    with st.expander("How This Plan Was Built (Sources & Tool Trace)"):
        st.markdown("**Retrieved Wikivoyage Citations**")
        if result.citations:
            for c in result.citations:
                st.markdown(f"- **{c['city']} — {c['section']}** ([link]({c['source_url']})) · score: `{c['score']:.4f}`")
        else:
            st.caption("No Wikivoyage chunks retrieved (ingest destination guides in the Knowledge Base page).")
        st.markdown("**Execution Trace**")
        st.json(result.tool_trace)
