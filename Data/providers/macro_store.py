"""The last good answer for every macro indicator, kept in SQLite.

Monthly figures change once a month, so they are read from here and only looked up again
when they are due. When all sources fail, the stored numbers stay on the page.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from Data.providers.macro_sources import LiveSeries

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "memory" / "macro.db"


@dataclass(frozen=True)
class Stored:
    series: LiveSeries
    checked_at: float  # when a source last answered, in Unix seconds


def _open() -> sqlite3.Connection:
    path = Path(os.environ.get("FINGENT_MACRO_DB", "").strip() or DEFAULT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS macro_series (id TEXT PRIMARY KEY, "
        "points TEXT NOT NULL, source_name TEXT NOT NULL, source_url TEXT NOT NULL, "
        "checked_at REAL NOT NULL)"
    )
    return conn


def load() -> dict[str, Stored]:
    """Empty when the file cannot be read: the page then asks the sources."""
    try:
        with closing(_open()) as conn:
            rows = conn.execute(
                "SELECT id, points, source_name, source_url, checked_at FROM macro_series"
            ).fetchall()
        return {
            r[0]: Stored(LiveSeries(json.loads(r[1]), r[2], r[3]), r[4]) for r in rows
        }
    except (sqlite3.Error, OSError, ValueError):
        return {}


def save(found: dict[str, LiveSeries]) -> None:
    now = time.time()
    with closing(_open()) as conn, conn:
        for key, live in found.items():
            row = conn.execute(
                "SELECT points FROM macro_series WHERE id = ?", (key,)
            ).fetchone()
            if row and json.loads(row[0])[-1]["date"] > live.points[-1]["date"]:
                # A slower backup source answered: keep the newer numbers, ask again soon.
                continue
            conn.execute(
                "INSERT OR REPLACE INTO macro_series VALUES (?, ?, ?, ?, ?)",
                (key, json.dumps(live.points), live.source_name, live.source_url, now),
            )
