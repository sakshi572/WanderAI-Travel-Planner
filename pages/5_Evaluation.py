"""Page 5: Run real RAG retrieval evaluation (Hit@3, Hit@5, MRR) with zero fabricated scores."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, get_settings
from src.eval.rag_eval import load_eval_queries, run_chroma_eval

EVAL_PATH = PROJECT_ROOT / "src" / "eval" / "sample_queries.json"

st.set_page_config(page_title="Evaluation | WanderAI", page_icon="📊", layout="wide")
st.title("📊 RAG Retrieval Evaluation")
st.caption(
    "Runs Hit@3, Hit@5, and Mean Reciprocal Rank (MRR) directly against your local ChromaDB index. "
    "No results are pre-filled or fabricated."
)

settings = get_settings()
queries = load_eval_queries(EVAL_PATH)
st.write(f"Loaded **{len(queries)}** starter queries from `src/eval/sample_queries.json`.")

use_filter = st.checkbox("Compare with city metadata filter vs. unfiltered global search", value=True)
if st.button("Run Retrieval Evaluation", type="primary"):
    with st.spinner("Evaluating ChromaDB retrieval via local Ollama embeddings..."):
        try:
            res_filtered = run_chroma_eval(EVAL_PATH, settings, use_city_filter=True)
            st.subheader("With City Metadata Filter")
            c1, c2, c3 = st.columns(3)
            c1.metric("Hit@3", f"{res_filtered['hit_at'][3]:.3f}")
            c2.metric("Hit@5", f"{res_filtered['hit_at'][5]:.3f}")
            c3.metric("MRR", f"{res_filtered['mrr']:.3f}")
            st.dataframe(pd.DataFrame(res_filtered["details"]), use_container_width=True, hide_index=True)

            if use_filter:
                res_unfiltered = run_chroma_eval(EVAL_PATH, settings, use_city_filter=False)
                st.subheader("Without City Metadata Filter (Baseline)")
                u1, u2, u3 = st.columns(3)
                u1.metric("Hit@3", f"{res_unfiltered['hit_at'][3]:.3f}")
                u2.metric("Hit@5", f"{res_unfiltered['hit_at'][5]:.3f}")
                u3.metric("MRR", f"{res_unfiltered['mrr']:.3f}")
        except Exception as exc:
            st.error(
                f"Evaluation failed: {exc}. Make sure Ollama is running with `{settings.ollama_embed_model}` "
                "and that you have ingested the destinations listed in `sample_queries.json`."
            )

st.divider()
st.caption(
    "Optional benchmark reference: For constraint-planning research comparisons, see "
    "OSU-NLP-Group/TravelPlanner (https://huggingface.co/datasets/osunlp/TravelPlanner, US-only 2022 data)."
)
