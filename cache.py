"""
cache.py — SQLite-backed cache keyed on (tool_name, query), so repeated dev
runs and eval sweeps don't re-hit rate-limited APIs for the same query.
"""

import sqlite3
import json
import time
from pathlib import Path

DB_PATH = Path(__file__).parent / "cache.sqlite3"
TTL_SECONDS = 60 * 60 * 24 * 7  # 1 week


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            tool TEXT NOT NULL,
            query TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (tool, query)
        )
    """)
    return conn


def get(tool: str, query: str):
    conn = _connect()
    row = conn.execute(
        "SELECT payload, created_at FROM cache WHERE tool = ? AND query = ?",
        (tool, query),
    ).fetchone()
    conn.close()
    if row is None:
        return None
    payload, created_at = row
    if time.time() - created_at > TTL_SECONDS:
        return None
    return json.loads(payload)


def set_(tool: str, query: str, payload_obj):
    conn = _connect()
    conn.execute(
        "INSERT OR REPLACE INTO cache (tool, query, payload, created_at) VALUES (?, ?, ?, ?)",
        (tool, query, json.dumps(payload_obj), time.time()),
    )
    conn.commit()
    conn.close()


def cached_call(tool_name: str, query: str, fn, *args, **kwargs):
    """fn must return a list of dicts (or objects with __dict__) that are
    JSON-serializable — used to wrap search_arxiv/search_github."""
    hit = get(tool_name, query)
    if hit is not None:
        return hit
    result = fn(query, *args, **kwargs)
    serializable = [r.__dict__ for r in result]
    set_(tool_name, query, serializable)
    return serializable
