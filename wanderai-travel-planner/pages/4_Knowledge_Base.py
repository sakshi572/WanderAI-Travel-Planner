"""Page 4: Manage Wikivoyage RAG knowledge base ingestion and test semantic search."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import DEFAULT_STARTER_DESTINATIONS, get_settings
from src.db.repository import DatabaseRepository
from src.rag.ingest import ingest_destinations
from src.rag.retriever import retrieve_chunks
from src.rag.vector_store import collection_stats

st.set_page_config(page_title="Knowledge Base | WanderAI", page_icon="📚", layout="wide")
st.title("📚 Wikivoyage RAG Knowledge Base")

settings = get_settings()
repo = DatabaseRepository(settings.sqlite_db_path)

stats = collection_stats(settings)
c1, c2, c3 = st.columns(3)
c1.metric("ChromaDB Collection", stats["collection_name"])
c2.metric("Total Indexed Chunks", stats["count"])
c3.metric("Embedding Model", settings.ollama_embed_model)

st.markdown("### Ingest Destinations")
default_selection = ", ".join(DEFAULT_STARTER_DESTINATIONS[:5])
custom_input = st.text_input(
    "Wikivoyage destination titles (comma-separated)",
    value=default_selection,
)
col_a, col_b = st.columns(2)
skip_embed = col_a.checkbox("Skip embedding (fetch & chunk JSONL only — no Ollama needed)", value=False)
force_refresh = col_b.checkbox("Force refresh cached Wikivoyage downloads", value=False)

if st.button("Run Ingestion", type="primary"):
    cities = [c.strip() for c in custom_input.split(",") if c.strip()]
    if not cities:
        st.warning("Enter at least one destination title.")
    else:
        with st.spinner(f"Ingesting {len(cities)} Wikivoyage guide(s)..."):
            summary = ingest_destinations(
                cities,
                settings,
                force_refresh=force_refresh,
                skip_embed=skip_embed,
            )
        st.json(summary)
        if summary["failed"]:
            st.warning("Some destinations failed. Check titles and network access.")
        else:
            st.success(f"Processed {summary['total_chunks']} chunks!")

st.divider()
st.markdown("### Indexed Sources (SQLite Metadata)")
sources = repo.list_rag_sources()
if sources:
    st.dataframe(pd.DataFrame(sources), use_container_width=True, hide_index=True)
else:
    st.caption("No Wikivoyage guides ingested yet.")

st.divider()
st.markdown("### Test Semantic Retrieval")
q_city = st.text_input("City filter (optional)", value="")
q_text = st.text_input("Search query", value="best local food and budget markets")
if st.button("Search ChromaDB"):
    try:
        hits = retrieve_chunks(q_text, settings, city=q_city or None, top_k=5)
        if not hits:
            st.info("No matching chunks found.")
        for i, h in enumerate(hits, start=1):
            with st.expander(f"#{i} — {h['city']} / {h['section']} (distance: {h['score']:.4f})"):
                st.write(h["text"])
                st.caption(f"Source: {h['source_url']} ({h['source_license']})")
    except Exception as exc:
        st.error(f"Retrieval failed (ensure Ollama is running and guides are embedded): {exc}")
