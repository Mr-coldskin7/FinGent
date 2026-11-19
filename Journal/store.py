"""SQLite 决策日志：runs / decisions / outcomes。只追加；按 mode（live / backtest:<run_id>）隔离。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, started_at TEXT, finished_at TEXT, status TEXT, trading_day TEXT, detail TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY, mode TEXT, symbol TEXT, trading_day TEXT, strategy TEXT, version TEXT,
    base_position REAL, target_position REAL, snapshot_id TEXT, decided_at TEXT,
    late INTEGER, backfilled INTEGER, flags TEXT, payload TEXT,
    UNIQUE(mode, symbol, trading_day, strategy, version)
);
CREATE TABLE IF NOT EXISTS outcomes (
    decision_id INTEGER, horizon INTEGER, entry_date TEXT, exit_date TEXT, stock_return REAL,
    bench_return REAL, excess_return REAL, vol_norm_excess REAL, scored_at TEXT,
    UNIQUE(decision_id, horizon)
);
CREATE INDEX IF NOT EXISTS ix_decisions_mode_day ON decisions(mode, strategy, version, trading_day);
"""

_DECISION_COLS = (
    "id, mode, symbol, trading_day, strategy, version, base_position, target_position, "
    "snapshot_id, decided_at, late, backfilled, flags, payload"
)


@dataclass
class Decision:
    mode: str
    symbol: str
    trading_day: str
    strategy: str
    version: str
    base_position: float
    target_position: float
    snapshot_id: str
    decided_at: str
    late: bool = False
    backfilled: bool = False
    flags: list[str] = field(default_factory=list)
    payload: dict = field(default_factory=dict)
    id: int | None = None


def _row_to_decision(r: sqlite3.Row) -> Decision:
    return Decision(
        id=r["id"],
        mode=r["mode"],
        symbol=r["symbol"],
        trading_day=r["trading_day"],
        strategy=r["strategy"],
        version=r["version"],
        base_position=r["base_position"],
        target_position=r["target_position"],
        snapshot_id=r["snapshot_id"],
        decided_at=r["decided_at"],
        late=bool(r["late"]),
        backfilled=bool(r["backfilled"]),
        flags=json.loads(r["flags"] or "[]"),
        payload=json.loads(r["payload"] or "{}"),
    )


def _rowid(cur: sqlite3.Cursor) -> int:
    """INSERT 之后的 rowid；成功的 INSERT 总会给出。"""
    if cur.lastrowid is None:
        raise RuntimeError("INSERT 未返回 rowid")
    return cur.lastrowid


class JournalStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c, c:
            c.executescript(_SCHEMA)
            c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        return c

    def _query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with closing(self._conn()) as c:
            return c.execute(sql, args).fetchall()

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with closing(self._conn()) as c, c:
            return c.execute(sql, args)

    # ── runs ──
    def start_run(self, started_at: str) -> int:
        return _rowid(
            self._exec(
                "INSERT INTO runs (started_at, status) VALUES (?, 'running')",
                (started_at,),
            )
        )

    def finish_run(
        self,
        run_id: int,
        status: str,
        trading_day: str | None,
        detail: dict,
        finished_at: str | None = None,
    ) -> None:
        finished_at = finished_at or datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        self._exec(
            "UPDATE runs SET finished_at=?, status=?, trading_day=?, detail=? WHERE id=?",
            (
                finished_at,
                status,
                trading_day,
                json.dumps(detail, ensure_ascii=False, default=str),
                run_id,
            ),
        )

    def runs(self, since: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM runs", ()
        if since:
            sql, args = sql + " WHERE started_at >= ?", (since,)
        out = []
        for r in self._query(sql + " ORDER BY id", args):
            d = dict(r)
            d["detail"] = json.loads(d["detail"]) if d["detail"] else {}
            out.append(d)
        return out

    # ── decisions ──
    def record_decision(self, d: Decision) -> bool:
        cur = self._exec(
            "INSERT OR IGNORE INTO decisions (mode, symbol, trading_day, strategy, version, base_position, "
            "target_position, snapshot_id, decided_at, late, backfilled, flags, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                d.mode,
                d.symbol,
                d.trading_day,
                d.strategy,
                d.version,
                d.base_position,
                d.target_position,
                d.snapshot_id,
                d.decided_at,
                int(d.late),
                int(d.backfilled),
                json.dumps(d.flags, ensure_ascii=False),
                json.dumps(d.payload, ensure_ascii=False, default=str),
            ),
        )
        if cur.rowcount:
            d.id = _rowid(cur)
        return bool(cur.rowcount)

    def decisions(
        self,
        mode: str,
        symbol: str | None = None,
        strategy: str | None = None,
        version: str | None = None,
    ) -> list[Decision]:
        sql, args = f"SELECT {_DECISION_COLS} FROM decisions WHERE mode = ?", [mode]
        for col, val in (
            ("symbol", symbol),
            ("strategy", strategy),
            ("version", version),
        ):
            if val is not None:
                sql += f" AND {col} = ?"
                args.append(val)
        return [
            _row_to_decision(r)
            for r in self._query(sql + " ORDER BY trading_day, id", tuple(args))
        ]

    def last_trading_day(self, mode: str, strategy: str, version: str) -> str | None:
        rows = self._query(
            "SELECT MAX(trading_day) AS d FROM decisions WHERE mode=? AND strategy=? AND version=?",
            (mode, strategy, version),
        )
        return rows[0]["d"] if rows else None

    def first_trading_day(self, mode: str, strategy: str, version: str) -> str | None:
        rows = self._query(
            "SELECT MIN(trading_day) AS d FROM decisions WHERE mode=? AND strategy=? AND version=?",
            (mode, strategy, version),
        )
        return rows[0]["d"] if rows else None

    def unscored(self, mode: str, horizon: int) -> list[Decision]:
        rows = self._query(
            f"SELECT {_DECISION_COLS} FROM decisions d WHERE mode = ? AND strategy = 'quant' "
            "AND NOT EXISTS (SELECT 1 FROM outcomes o WHERE o.decision_id = d.id AND o.horizon = ?) "
            "ORDER BY trading_day, id",
            (mode, horizon),
        )
        return [_row_to_decision(r) for r in rows]

    # ── outcomes ──
    def record_outcome(
        self,
        decision_id: int,
        horizon: int,
        outcome: dict[str, Any],
        scored_at: str | None = None,
    ) -> None:
        scored_at = scored_at or datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        self._exec(
            "INSERT OR IGNORE INTO outcomes (decision_id, horizon, entry_date, exit_date, stock_return, "
            "bench_return, excess_return, vol_norm_excess, scored_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                decision_id,
                horizon,
                outcome.get("entry_date"),
                outcome.get("exit_date"),
                outcome.get("stock_return"),
                outcome.get("bench_return"),
                outcome.get("excess_return"),
                outcome.get("vol_norm_excess"),
                scored_at,
            ),
        )

    def outcomes(self, mode: str) -> list[dict]:
        rows = self._query(
            "SELECT o.*, d.symbol, d.strategy, d.trading_day FROM outcomes o JOIN decisions d ON d.id = o.decision_id "
            "WHERE d.mode = ? ORDER BY d.trading_day, d.symbol, o.horizon",
            (mode,),
        )
        return [dict(r) for r in rows]
