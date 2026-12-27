"""WanderAI — Local, privacy-first AI travel planner powered by Ollama, LangChain & ChromaDB."""

from __future__ import annotations

import streamlit as st

from src.agent.planner import check_ollama_health
from src.config import get_settings
from src.db.repository import DatabaseRepository
from src.rag.vector_store import collection_stats

st.set_page_config(
    page_title="WanderAI – Intelligent Travel Planner",
    page_icon="🧭",
    layout="wide",
)

settings = get_settings()
settings.ensure_dirs()
repo = DatabaseRepository(settings.sqlite_db_path)

st.title("🧭 WanderAI – Intelligent Travel Planner")
st.caption(
    "Privacy-first, budget-aware itinerary planning powered by local Llama 3.2 (Ollama), "
    "ChromaDB RAG, SQLite, and open travel APIs."
)

# Live system status
health = check_ollama_health(settings)
try:
    chroma_info = collection_stats(settings)
except Exception as exc:
    chroma_info = {"exists": False, "count": 0, "error": str(exc)}
saved_trips = repo.list_trips()

with st.sidebar:
    st.subheader("System Status")
    if health["online"]:
        st.success("Ollama: Online")
        if health["models"]:
            st.write("Pulled models:", ", ".join(health["models"]))
        else:
            st.warning("No models pulled yet. Run `ollama pull llama3.2:3b` and `ollama pull nomic-embed-text`.")
    else:
        st.error("Ollama: Offline")
        st.caption(
            "Start Ollama locally, then pull:\n"
            "`ollama pull llama3.2:3b`\n"
            "`ollama pull nomic-embed-text`"
        )
    st.divider()
    st.caption(f"LLM: `{settings.ollama_llm_model}`")
    st.caption(f"Embed: `{settings.ollama_embed_model}`")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Ollama Status", "Online" if health["online"] else "Offline")
col2.metric("Indexed RAG Chunks", chroma_info.get("count", 0))
col3.metric("Indexed Guides", len(repo.list_rag_sources()))
col4.metric("Saved Trips", len(saved_trips))

st.divider()

st.subheader("How WanderAI Works")
left, right = st.columns(2)
with left:
    st.markdown(
        """
        1. **Ingest Guides (`Knowledge Base`)**: Fetches English Wikivoyage travel guides via the
           official MediaWiki Action API, splits them by section, embeds locally with `nomic-embed-text`,
           and persists vectors in ChromaDB.
        2. **Plan Trip (`Plan Trip`)**: Combines Wikivoyage RAG excerpts with live Open-Meteo weather
           forecasts and optional OpenStreetMap Overpass POIs, then generates a structured JSON itinerary
           with Llama 3.2 via Ollama.
        3. **Verify Deterministically**: Python recomputes every daily total, flags budget overruns,
           detects duplicate stops, measures grounding coverage, and warns about outdoor rain risk.
        """
    )
with right:
    st.markdown(
        """
        4. **Map & Budget (`Trip Map & Budget`)**: Plots verified OpenStreetMap coordinates on an
           interactive Folium route map (never inventing fake pins) and converts totals via Frankfurter.
        5. **Save & Export (`Saved Trips`)**: Persists trips, custom expenses, and notes in SQLite,
           with one-click Markdown and JSON downloads.
        6. **Evaluate (`Evaluation`)**: Measures `Hit@3`, `Hit@5`, and `MRR` on real ingested chunks
           — comparing with and without city metadata filtering.
        """
    )

st.info("Use the sidebar pages to ingest destinations, plan your first trip, inspect maps, and run RAG evaluations.")

st.divider()
st.caption(
    "Data attributions: Travel guides © Wikivoyage contributors (CC BY-SA 4.0) · "
    "Weather data by Open-Meteo.com (CC BY 4.0) · Map & POI data © OpenStreetMap contributors (ODbL) · "
    "Exchange rates by Frankfurter (api.frankfurter.dev)."
)
