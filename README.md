# WanderAI – Intelligent Travel Planner

A local, privacy-first, budget-aware AI travel planning app built with **Python**, **Streamlit**, **LangChain**, **Ollama (Llama 3.2)**, **ChromaDB**, **SQLite**, and open travel APIs.

> **Final-Year Project Scope Note:** This project does **not** train an LLM from scratch and does **not** use IoT hardware. It uses pretrained local models via Ollama (`llama3.2:3b` / `llama3.2:1b` and `nomic-embed-text`) combined with grounded Retrieval-Augmented Generation (RAG), live open APIs, and deterministic Python verification.

## Architecture

```mermaid
flowchart LR
    U[User in Streamlit UI] --> P[Planner: Guided Pipeline or Agent Mode]
    P --> RAG[ChromaDB Vector Store<br/>Wikivoyage CC BY-SA 4.0]
    P --> W[Open-Meteo API<br/>Geocoding + Daily Forecast]
    P --> O[Overpass API / Nominatim<br/>Real OSM POIs + Coords]
    P --> FX[Frankfurter API<br/>Currency Rates]
    P --> LLM[Ollama Local LLM<br/>Llama 3.2 3B / 1B]
    LLM --> V[Deterministic Python Verifier<br/>Budget, Duplicates, Rain Risk]
    V --> DB[(SQLite DB<br/>Trips, Expenses, Cache)]
    V --> U
```

## What Makes WanderAI Different

- **100% Local AI:** Zero paid LLM API keys — trip preferences stay on your machine.
- **Hybrid Grounding:** Combines Wikivoyage travel-guide text (RAG) with real coordinates, weather forecasts, and live exchange rates.
- **Deterministic Verification Layer:** Python recomputes daily and total budgets, detects duplicate stops, checks grounding coverage, and warns about outdoor rain risk instead of trusting LLM arithmetic.
- **Honest Small-Model Handling:** Includes both a LangChain tool-calling **Agent Mode** and a reliable **Guided Pipeline Mode** with JSON schema validation, retry, and automatic fallback when a 1B/3B model struggles with tool calls.
- **No Fabricated Pins or Rates:** Refuses to plot fake `(0, 0)` map markers or invent exchange rates/weather forecasts when APIs are unavailable.

## Folder Structure

```text
wanderai-travel-planner/
├── app.py                          # Home dashboard & Ollama status check
├── pages/
│   ├── 1_Plan_Trip.py              # Trip form, generation, verification & refinement
│   ├── 2_Trip_Map_and_Budget.py    # Folium route map, cost chart & FX converter
│   ├── 3_Saved_Trips.py            # SQLite trip history, expenses, notes & exports
│   ├── 4_Knowledge_Base.py         # Wikivoyage ingestion & semantic search preview
│   └── 5_Evaluation.py             # Live Hit@3, Hit@5 & MRR evaluation
├── src/
│   ├── config.py                   # .env configuration & defaults
│   ├── schemas.py                  # Pydantic v2 models
│   ├── export.py                   # Markdown & JSON exporters
│   ├── data_sources/               # Wikivoyage, Open-Meteo, OSM & Frankfurter clients
│   ├── rag/                        # Preprocessor, nomic-embed-text wrapper, ChromaDB, ingest CLI
│   ├── agent/                      # Prompts, LangChain tools, planner & verifier
│   ├── db/                         # SQLite schema.sql & parameterized repository
│   └── eval/                       # RAG evaluation runner & starter query set
├── data/                           # Local caches, ChromaDB & SQLite DB (gitignored)
├── tests/                          # Offline pytest suite + optional integration test
├── .env.example
├── pytest.ini
└── requirements.txt
```

## Setup & Quick Start

1. **Create and activate a virtual environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Install Ollama and pull local models**
   - Install Ollama from [ollama.com](https://ollama.com/).
   - Pull the chat and embedding models:
     ```bash
     ollama pull llama3.2:3b      # or llama3.2:1b on low-RAM / CPU-only laptops
     ollama pull nomic-embed-text # 768-dim local embeddings (~274 MB)
     ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `WANDERAI_USER_AGENT` in `.env` with your app name and email (required by Wikimedia and OpenStreetMap policies).

4. **Ingest Wikivoyage travel guides into ChromaDB**
   ```bash
   # Starter 3 cities (quick test):
   python -m src.rag.ingest --destinations Jaipur Kyoto Paris

   # Or all 15 starter destinations:
   python -m src.rag.ingest --all

   # Or fetch & chunk JSONL only without Ollama running:
   python -m src.rag.ingest --destinations Jaipur --skip-embed
   ```

5. **Run the Streamlit web app**
   ```bash
   streamlit run app.py
   ```

6. **Run tests**
   ```bash
   pytest                     # Fast offline unit + mocked API tests
   pytest -m integration      # Requires running local Ollama server
   ```

## Data Sources, Licenses & Policies

| Source | Endpoint / Reference | API Key | Attribution / Policy |
|---|---|---|---|
| **Wikivoyage** | `https://en.wikivoyage.org/w/api.php` | None | CC BY-SA 4.0; descriptive `User-Agent` required |
| **Open-Meteo** | `https://geocoding-api.open-meteo.com/v1/search`, `https://api.open-meteo.com/v1/forecast` | None | CC BY 4.0; non-commercial free tier (~16-day horizon) |
| **OpenStreetMap** | Overpass (`https://overpass-api.de/api/interpreter`), Nominatim (`https://nominatim.openstreetmap.org/search`) | None | © OpenStreetMap contributors (ODbL); strict rate limits & `User-Agent` |
| **Frankfurter** | `https://api.frankfurter.dev/v1/latest` (v2 also at `/v2/rates`) | None | Open-source reference exchange rates |
| **TravelPlanner (optional eval ref)** | `https://huggingface.co/datasets/osunlp/TravelPlanner` | None | US-only 2022 planning benchmark (not primary corpus) |

> **Bulk Wikivoyage note:** Legacy Wikimedia XML dumps (`dumps.wikimedia.org`) are deprecated and scheduled to sunset in January 2027 in favor of **MediaWiki Content File Exports** (`https://wikitech.wikimedia.org/wiki/MediaWiki_Content_File_Exports`). This app uses the live Action API with local caching for its small curated corpus.

## Evaluation

Run the **Evaluation** page inside Streamlit (or call `src.eval.rag_eval.run_chroma_eval`) after ingesting the destinations listed in `src/eval/sample_queries.json`. No benchmark numbers are pre-filled or claimed until you actually run the evaluation on your local index.

## Known Limitations

- Small local models (`llama3.2:1b` / `3b`) can still make occasional factual, formatting, or reasoning mistakes and run slowly on CPU-only laptops.
- Wikivoyage guides vary in depth across cities; some major cities split attractions across district subpages (e.g., `Tokyo/Shibuya`), and listed prices may be outdated.
- No real-time flight, train, or hotel booking availability/pricing.
- Open-Meteo live forecasts cover roughly the next 16 days only; dates further out show an explicit unavailable notice.
- Public Overpass/Nominatim servers enforce strict usage limits and are unsuitable for high-traffic production use without self-hosting.
- Single-user local SQLite/ChromaDB setup (no authentication or cloud sync).
- Local-compute note: ensure sufficient disk space (several GB for Ollama weights + packages) and RAM (8–16 GB recommended for `llama3.2:3b`), and never commit `.env` or personal trip databases.
