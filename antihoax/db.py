"""SQLite storage for Anti-Timpa fact-checks, embeddings, ingestion runs, and web checks."""
import os
import sqlite3
from contextlib import contextmanager

from antihoax import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS fact_checks (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT NOT NULL,
    label TEXT NOT NULL,
    source_label TEXT,
    url TEXT,
    body TEXT,
    published_at TEXT,
    created_at REAL NOT NULL,
    UNIQUE(source, external_id)
);

CREATE TABLE IF NOT EXISTS fact_check_vectors (
    fact_check_id INTEGER NOT NULL REFERENCES fact_checks(id),
    model TEXT NOT NULL,
    kind TEXT NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (fact_check_id, model, kind)
);

CREATE TABLE IF NOT EXISTS ingest_runs (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL,
    fetched INTEGER,
    inserted INTEGER,
    error TEXT
);

CREATE TABLE IF NOT EXISTS web_checks (
    id INTEGER PRIMARY KEY,
    content_hash TEXT NOT NULL,
    input_kind TEXT NOT NULL,
    image_file TEXT,
    input_text TEXT,
    extracted_claim TEXT,
    claimed_outlet TEXT,
    verdict_label TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0,
    summary_id TEXT NOT NULL,
    visual_signals TEXT,
    forensics TEXT,
    fact_check_id INTEGER REFERENCES fact_checks(id),
    match_score REAL,
    same_claim REAL,
    opposite_claim REAL,
    news_evidence TEXT,
    vision_model TEXT,
    vision_raw TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    cost_usd REAL,
    cached INTEGER NOT NULL DEFAULT 0,
    verdict_logic INTEGER,
    processing_ms REAL,
    publish_requested INTEGER NOT NULL DEFAULT 0,
    publish_status TEXT NOT NULL DEFAULT 'none',
    publish_note TEXT,
    publish_token TEXT,
    published_at REAL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_web_checks_hash ON web_checks(content_hash, created_at);
CREATE INDEX IF NOT EXISTS idx_web_checks_publish ON web_checks(publish_status, created_at);

CREATE TABLE IF NOT EXISTS app_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _open() -> sqlite3.Connection:
    path = config.settings.db_path
    if path != ":memory:":
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def get_conn():
    """Open a connection, commit on success, roll back on error, always close."""
    conn = _open()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Columns added after the initial web_checks table; CREATE TABLE IF NOT EXISTS won't add them.
MIGRATIONS = [
    ("web_checks", "prompt_tokens", "INTEGER"),
    ("web_checks", "completion_tokens", "INTEGER"),
    ("web_checks", "total_tokens", "INTEGER"),
    ("web_checks", "cost_usd", "REAL"),
    ("web_checks", "publish_token", "TEXT"),
    ("web_checks", "verdict_logic", "INTEGER"),
]


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        for table, column, decl in MIGRATIONS:
            existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
