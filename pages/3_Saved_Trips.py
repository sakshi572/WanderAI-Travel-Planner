"""Page 3: SQLite saved trips workspace, expense tracker, notes, export, and deletion."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import get_settings
from src.db.repository import DatabaseRepository
from src.export import itinerary_to_json, itinerary_to_markdown

st.set_page_config(page_title="Saved Trips | WanderAI", page_icon="💾", layout="wide")
st.title("💾 Saved Trips Workspace")

settings = get_settings()
repo = DatabaseRepository(settings.sqlite_db_path)

trips = repo.list_trips()
if not trips:
    st.info("No trips saved yet. Generate an itinerary on **Plan Trip** and click **Save Trip to SQLite**.")
    st.stop()

summary_df = pd.DataFrame(
    [
        {
            "ID": t["id"],
            "Title": t["title"],
            "Destination": t["destination"],
            "Start": t["start_date"],
            "Days": t["days"],
            "Budget": f"{t['budget_amount']:,.2f} {t['budget_currency']}",
            "Estimated": f"{t['total_estimated_cost']:,.2f} {t['budget_currency']}",
            "Activities": t["activity_count"],
            "Mode": t["mode_used"],
        }
        for t in trips
    ]
)
st.dataframe(summary_df, use_container_width=True, hide_index=True)

selected_id = st.selectbox(
    "Open trip",
    options=[t["id"] for t in trips],
    format_func=lambda tid: next(f"#{t['id']} — {t['title']} ({t['destination']})" for t in trips if t["id"] == tid),
)
trip = repo.get_trip(selected_id)
if trip is None:
    st.error("Trip not found.")
    st.stop()

itin = trip["itinerary"]
st.divider()
st.subheader(itin.title)
st.write(f"**Dates:** starting `{trip['start_date']}` ({trip['days']} days) · **Budget:** `{trip['budget_amount']:,.2f} {trip['budget_currency']}` · **Model:** `{trip['llm_model']}`")

for day in itin.days:
    with st.expander(f"Day {day.day_number} ({day.date_str}) — {day.theme}"):
        for act in day.activities:
            st.markdown(f"- **{act.slot.title()}:** {act.title} ({act.estimated_cost:,.2f} {act.cost_currency}) `{act.source_type}`")

st.markdown("### Notes")
notes = st.text_area("Trip notes", value=trip.get("notes", ""), height=90)
if st.button("Update Notes"):
    repo.update_trip_notes(selected_id, notes)
    st.success("Notes updated.")

st.markdown("### Logged Expenses")
expenses = trip.get("expenses", [])
if expenses:
    st.dataframe(pd.DataFrame(expenses)[["id", "day_number", "label", "category", "amount", "currency", "notes"]], use_container_width=True, hide_index=True)
else:
    st.caption("No expenses logged for this trip yet.")

with st.form("add_expense_form"):
    e1, e2, e3, e4 = st.columns(4)
    exp_label = e1.text_input("Expense", placeholder="e.g., Metro pass")
    exp_amount = e2.number_input("Amount", min_value=0.0, value=200.0, step=50.0)
    exp_cat = e3.selectbox("Category", options=["food", "transport", "tickets", "stay", "shopping", "misc"])
    exp_day = e4.number_input("Day", min_value=1, max_value=int(trip["days"]), value=1)
    if st.form_submit_button("Add Expense") and exp_label.strip():
        repo.add_expense(
            selected_id,
            exp_label,
            float(exp_amount),
            trip["budget_currency"],
            category=exp_cat,
            day_number=int(exp_day),
        )
        st.rerun()

st.divider()
b1, b2, b3 = st.columns(3)
b1.download_button(
    "Export Markdown",
    data=itinerary_to_markdown(itin),
    file_name=f"trip_{selected_id}.md",
    mime="text/markdown",
    use_container_width=True,
)
b2.download_button(
    "Export JSON",
    data=itinerary_to_json(itin),
    file_name=f"trip_{selected_id}.json",
    mime="application/json",
    use_container_width=True,
)
if b3.button("Delete Trip", type="secondary", use_container_width=True):
    repo.delete_trip(selected_id)
    st.success(f"Deleted trip #{selected_id}.")
    st.rerun()
