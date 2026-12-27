PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS trips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    destination TEXT NOT NULL,
    origin TEXT,
    start_date TEXT NOT NULL,
    days INTEGER NOT NULL CHECK (days BETWEEN 1 AND 7),
    travelers INTEGER NOT NULL DEFAULT 1 CHECK (travelers >= 1),
    budget_amount REAL NOT NULL CHECK (budget_amount > 0),
    budget_currency TEXT NOT NULL DEFAULT 'INR',
    pace TEXT NOT NULL DEFAULT 'moderate',
    interests_json TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL DEFAULT '',
    mode_used TEXT NOT NULL DEFAULT 'guided',
    llm_model TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS itinerary_days (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id INTEGER NOT NULL,
    day_number INTEGER NOT NULL,
    date_str TEXT NOT NULL DEFAULT '',
    theme TEXT NOT NULL DEFAULT '',
    weather_summary TEXT NOT NULL DEFAULT '',
    daily_cost_estimate REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (trip_id) REFERENCES trips(id) ON DELETE CASCADE,
    UNIQUE (trip_id, day_number)
);

CREATE TABLE IF NOT EXISTS activities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day_id INTEGER NOT NULL,
    slot TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'sightseeing',
    latitude REAL,
    longitude REAL,
    estimated_cost REAL NOT NULL DEFAULT 0.0,
    cost_currency TEXT NOT NULL DEFAULT 'INR',
    is_outdoor INTEGER NOT NULL DEFAULT 0,
    source_type TEXT NOT NULL DEFAULT 'estimated_llm',
    source_ref TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (day_id) REFERENCES itinerary_days(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS expenses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id INTEGER NOT NULL,
    day_number INTEGER,
    label TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'misc',
    amount REAL NOT NULL CHECK (amount >= 0),
    currency TEXT NOT NULL DEFAULT 'INR',
    converted_amount REAL,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (trip_id) REFERENCES trips(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS api_cache (
    cache_key TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_sources (
    page_title TEXT PRIMARY KEY,
    city TEXT NOT NULL,
    source_url TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'indexed'
);

CREATE TABLE IF NOT EXISTS user_prefs (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_itinerary_days_trip ON itinerary_days(trip_id);
CREATE INDEX IF NOT EXISTS idx_activities_day ON activities(day_id);
CREATE INDEX IF NOT EXISTS idx_expenses_trip ON expenses(trip_id);
CREATE INDEX IF NOT EXISTS idx_api_cache_source ON api_cache(source_name);
