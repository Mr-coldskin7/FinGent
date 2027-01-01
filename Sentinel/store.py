"""全天候哨兵 SQLite 存储：events / alerts / push_logs / sentinel_runs（断点恢复）。

特性：
- 幂等写入：同一 event_id / alert_id / push_id 重复执行不会产生重复行，也不会覆盖已确认/已忽略状态；
- 断点续跑：sentinel_runs 记录每次巡检的阶段、待处理/已处理事件列表，进程中断后可无损续跑；
- 环境隔离：支持通过 FINGENT_SENTINEL_DB 指定路径（测试自动隔离到临时库）。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from Sentinel.schemas import (
    AlertStatus,
    Event,
    PushLog,
    ResolutionRecord,
    RiskAlert,
    RiskLevel,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "memory" / "sentinel.db"
SHANGHAI = ZoneInfo("Asia/Shanghai")
SCHEMA_VERSION = 4

# Alerts of feeds that people follow; each feed decides itself whether it pushes.
RSS_EVENT_PREFIX = "evt_rss_"

CATEGORY_LABELS = {
    "market": "行情",
    "filing": "公告",
    "news": "新闻",
    "macro": "宏观",
    "crypto": "加密",
    "aml": "可疑交易",
    "payment": "付款指令",
    "operations": "经营异常",
    "rss": "信息源",
    "other": "其他",
}
# Derived on every read, so alerts stored by older versions have a category too.
_CATEGORY = f"""CASE
    WHEN substr(a.event_id, 1, {len(RSS_EVENT_PREFIX)}) = '{RSS_EVENT_PREFIX}' THEN 'rss'
    WHEN json_extract(e.payload, '$.raw_data.kind') = 'payment_instruction' THEN 'payment'
    WHEN json_extract(e.payload, '$.raw_data.source_id') = 'sec_financials' THEN 'operations'
    WHEN e.event_type = 'suspicious_transaction' THEN 'aml'
    WHEN e.event_type = 'price_volume_anomaly' THEN 'market'
    WHEN e.event_type = 'filing_event' THEN 'filing'
    WHEN e.event_type = 'news_event' THEN 'news'
    WHEN e.event_type = 'macro_event' THEN 'macro'
    WHEN e.event_type = 'crypto_event' THEN 'crypto'
    ELSE 'other' END"""
_SIMULATED = "COALESCE(json_extract(e.payload, '$.raw_data.is_simulated'), 0)"
_JOINED = "alerts a LEFT JOIN events e ON e.event_id = a.event_id"
# An account that has its own copy of a patrol alert (bank cases) sees only that copy.
_VISIBLE = """a.owner IN ('', ?) AND NOT (a.owner = '' AND EXISTS (
    SELECT 1 FROM alerts own WHERE own.event_id = a.event_id || ?
    AND own.owner = ? AND own.owner != ''))"""
# Open alerts first, then by level; at the same level real alerts before simulated ones.
_URGENT = f"""CASE a.status WHEN 'pending' THEN 0 ELSE 1 END,
    CASE a.risk_level WHEN 'HIGH' THEN 0 WHEN 'MEDIUM' THEN 1 ELSE 2 END,
    {_SIMULATED}, a.created_at DESC, a.alert_id DESC"""

RunStatus = Literal["running", "completed", "failed", "recovered"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    symbol TEXT,
    trading_day TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    symbol TEXT,
    risk_level TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    FOREIGN KEY(event_id) REFERENCES events(event_id)
);
CREATE TABLE IF NOT EXISTS push_logs (
    push_id TEXT PRIMARY KEY,
    alert_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    status TEXT NOT NULL,
    sent_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sentinel_runs (
    run_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    target_day TEXT,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    pending_event_ids TEXT NOT NULL,
    processed_event_ids TEXT NOT NULL,
    failed_symbols TEXT NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS news_keys (
    owner TEXT NOT NULL,
    article_key TEXT NOT NULL,
    event_id TEXT NOT NULL,
    PRIMARY KEY (owner, article_key)
);
CREATE INDEX IF NOT EXISTS ix_alerts_event ON alerts(event_id);
CREATE INDEX IF NOT EXISTS ix_events_symbol_day ON events(symbol, trading_day);
CREATE INDEX IF NOT EXISTS ix_alerts_level_status ON alerts(risk_level, status, created_at);
CREATE INDEX IF NOT EXISTS ix_push_alert_channel ON push_logs(alert_id, channel, status);
CREATE INDEX IF NOT EXISTS ix_runs_status ON sentinel_runs(status, started_at);
"""


def default_sentinel_db_path() -> Path:
    env = os.environ.get("FINGENT_SENTINEL_DB", "").strip()
    return Path(env) if env else DEFAULT_DB_PATH


def owner_suffix(owner: str) -> str:
    """Tail of the ids of an account's own copies; empty for the shared ones."""
    return "_" + hashlib.sha256(owner.encode()).hexdigest()[:8] if owner else ""


def _now_iso() -> str:
    return datetime.now(SHANGHAI).isoformat(timespec="seconds")


def _row_to_run(r: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": r["run_id"],
        "mode": r["mode"],
        "target_day": r["target_day"],
        "started_at": r["started_at"],
        "updated_at": r["updated_at"],
        "finished_at": r["finished_at"],
        "status": r["status"],
        "stage": r["stage"],
        "pending_event_ids": json.loads(r["pending_event_ids"] or "[]"),
        "processed_event_ids": json.loads(r["processed_event_ids"] or "[]"),
        "failed_symbols": json.loads(r["failed_symbols"] or "[]"),
        "failed_sources": json.loads(r["failed_sources"] or "[]"),
        "market_quotes": json.loads(r["market_quotes"] or "[]"),
        "error": r["error"],
    }


class SentinelStore:
    """`owner` is an account id. Its alerts are private to it; alerts of the sentinel itself
    have no owner and everybody sees them. A store without an owner (patrol, push, replay
    export) never sees private alerts or events, so personal holdings cannot leak there."""

    def __init__(self, path: Path | str | None = None, owner: str = ""):
        self.owner = owner
        self.path = Path(path) if path is not None else default_sentinel_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as conn, conn:
            conn.executescript(_SCHEMA)
            for table in ("events", "alerts"):
                columns = {
                    r["name"] for r in conn.execute(f"PRAGMA table_info({table})")
                }
                if "owner" not in columns:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN owner TEXT NOT NULL DEFAULT ''"
                    )
            fields = {
                r["name"] for r in conn.execute("PRAGMA table_info(sentinel_runs)")
            }
            for name in ("failed_sources", "market_quotes"):
                if name not in fields:
                    conn.execute(
                        f"ALTER TABLE sentinel_runs ADD COLUMN {name} TEXT NOT NULL DEFAULT '[]'"
                    )
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _query(self, sql: str, args: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with closing(self._conn()) as conn:
            return conn.execute(sql, args).fetchall()

    @property
    def _visible_args(self) -> tuple[str, str, str]:
        return self.owner, owner_suffix(self.owner), self.owner

    def _exec(self, sql: str, args: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with closing(self._conn()) as conn, conn:
            return conn.execute(sql, args)

    # ───────────────────────── Events ─────────────────────────
    def save_event(self, event: Event) -> bool:
        """幂等保存事件；已存在相同 event_id 时跳过并返回 False。"""
        trading_day = str(event.raw_data.get("trading_day") or event.occurred_at[:10])
        cur = self._exec(
            "INSERT OR IGNORE INTO events "
            "(event_id, event_type, symbol, trading_day, occurred_at, detected_at, payload, owner) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.event_id,
                event.event_type,
                event.symbol,
                trading_day,
                event.occurred_at,
                event.detected_at,
                event.model_dump_json(),
                self.owner,
            ),
        )
        if not cur.rowcount and not self.owner:
            # So far only seen by one account; the sentinel found it too: now it is public.
            cur = self._exec(
                "UPDATE events SET owner = '', payload = ? "
                "WHERE event_id = ? AND owner != ''",
                (event.model_dump_json(), event.event_id),
            )
        return bool(cur.rowcount)

    def resolve_article(
        self,
        keys: list[str],
        event_id: str,
        *,
        revision: str = "",
        legacy_keys: Callable[[Event], list[str]] | None = None,
    ) -> str:
        """Reserve an id before save_event: one batch may contain two editions of it."""
        with closing(self._conn()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            reservation = f"v2:reserved:{event_id}"

            def lookup(key: str) -> str | None:
                existing = conn.execute(
                    "SELECT event_id FROM news_keys WHERE owner = ? AND article_key = ?",
                    (self.owner, key),
                ).fetchone()

                return existing["event_id"] if existing else None

            def remember(aliases: list[str], canonical: str) -> None:
                conn.executemany(
                    "INSERT OR IGNORE INTO news_keys(owner, article_key, event_id) VALUES (?,?,?)",
                    [(self.owner, key, canonical) for key in aliases],
                )

            # Lazily index the original edition in an older database. Its legacy
            # title-only aliases cannot tell an update from an identical replay.
            reserved = lookup(reservation) if revision else None
            if legacy_keys and not reserved:
                row = conn.execute(
                    "SELECT payload FROM events WHERE event_id = ? AND owner = ? AND event_type = 'news_event'",
                    (event_id, self.owner),
                ).fetchone()
                if row:
                    remember(
                        legacy_keys(Event.model_validate_json(row["payload"])), event_id
                    )
                    reserved = event_id
            canonical = next((match for key in keys if (match := lookup(key))), None)
            if not canonical:
                canonical = f"{event_id}_{revision}" if reserved else event_id
            remember([*keys, reservation] if revision else keys, canonical)
            return canonical

    def prior_production_news(self, event: Event) -> list[Event]:
        """Recent reports known at detection, scoped to the same account and issuer."""
        rows = self._query(
            "SELECT payload FROM events WHERE owner = ? AND symbol = ? "
            "AND event_type = 'news_event' AND json_extract(payload, '$.raw_data.production_signal') IS NOT NULL "
            "AND julianday(occurred_at) >= julianday(?) - 7 AND julianday(occurred_at) < julianday(?) "
            "AND julianday(detected_at) <= julianday(?) "
            "ORDER BY julianday(occurred_at) DESC, event_id LIMIT 3",
            (
                self.owner,
                event.symbol,
                event.occurred_at,
                event.occurred_at,
                event.detected_at,
            ),
        )
        return [Event.model_validate_json(r["payload"]) for r in reversed(rows)]

    def update_event(self, event: Event) -> None:
        """Write enrichment without moving the first observation time or changing the owner."""
        self._exec(
            "UPDATE events SET payload = ? WHERE event_id = ? AND owner = ?",
            (event.model_dump_json(), event.event_id, self.owner),
        )

    def alert_for_event(self, event_id: str) -> RiskAlert | None:
        rows = self._query(
            "SELECT payload FROM alerts WHERE owner = ? AND event_id = ? ORDER BY rowid LIMIT 1",
            (self.owner, event_id),
        )
        return RiskAlert.model_validate_json(rows[0]["payload"]) if rows else None

    def get_event(self, event_id: str) -> Event | None:
        rows = self._query(
            "SELECT payload FROM events WHERE event_id = ? AND owner IN ('', ?)",
            (event_id, self.owner),
        )
        return Event.model_validate_json(rows[0]["payload"]) if rows else None

    def list_events(self, symbol: str | None = None, limit: int = 200) -> list[Event]:
        sql = "SELECT payload FROM events WHERE owner IN ('', ?)"
        args: list[Any] = [self.owner]
        if symbol:
            sql += " AND symbol = ?"
            args.append(symbol.strip().upper())
        sql += " ORDER BY occurred_at ASC, event_id ASC LIMIT ?"
        args.append(limit)
        return [
            Event.model_validate_json(r["payload"])
            for r in self._query(sql, tuple(args))
        ]

    # ───────────────────────── Alerts ─────────────────────────
    def save_alert(self, alert: RiskAlert) -> bool:
        """幂等保存预警；已存在相同 alert_id 时跳过（保留人工确认/忽略状态）。"""
        cur = self._exec(
            "INSERT OR IGNORE INTO alerts "
            "(alert_id, event_id, symbol, risk_level, status, created_at, payload, owner) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                alert.alert_id,
                alert.event_id,
                alert.symbol,
                alert.risk_level,
                alert.status,
                alert.created_at,
                alert.model_dump_json(),
                self.owner,
            ),
        )
        return bool(cur.rowcount)

    def replace_pending_alert(self, alert: RiskAlert) -> RiskAlert:
        """Store the newest consultation of an event. A reviewed alert is never overwritten:
        the rerun is kept beside it under the next free id (…_2, …_3)."""
        base, n = alert.alert_id, 1
        while True:
            found = self.get_alert(alert.alert_id)
            if found is None:
                if self.save_alert(alert):
                    return alert
                owner_rows = self._query(
                    "SELECT owner FROM alerts WHERE alert_id = ?", (alert.alert_id,)
                )
                if owner_rows and owner_rows[0]["owner"] != self.owner:
                    n += 1
                    alert.alert_id = f"{base}_{n}"
                continue  # someone else just took this id
            owner_rows = self._query(
                "SELECT owner FROM alerts WHERE alert_id = ?", (alert.alert_id,)
            )
            row_owner = owner_rows[0]["owner"] if owner_rows else self.owner
            if row_owner == self.owner and found.status == "pending":
                replaced = self._exec(
                    "UPDATE alerts SET event_id = ?, risk_level = ?, created_at = ?, "
                    "payload = ? WHERE alert_id = ? AND status = 'pending' AND owner = ?",
                    (
                        alert.event_id,
                        alert.risk_level,
                        alert.created_at,
                        alert.model_dump_json(),
                        alert.alert_id,
                        self.owner,
                    ),
                )
                if replaced.rowcount:
                    return alert
                continue  # reviewed since it was read
            n += 1
            alert.alert_id = f"{base}_{n}"

    def get_alert(self, alert_id: str) -> RiskAlert | None:
        rows = self._query(
            f"SELECT a.payload FROM alerts a WHERE a.alert_id = ? AND {_VISIBLE}",
            (alert_id, *self._visible_args),
        )
        return RiskAlert.model_validate_json(rows[0]["payload"]) if rows else None

    def list_alerts(
        self,
        *,
        risk_level: RiskLevel | None = None,
        status: AlertStatus | None = None,
        symbol: str | None = None,
        portfolio_id: str | None = None,
        limit: int = 100,
    ) -> list[RiskAlert]:
        rows = self.list_alert_rows(
            risk_level=risk_level,
            status=status,
            symbol=symbol,
            portfolio_id=portfolio_id,
            limit=limit,
        )
        return [r["alert"] for r in rows]

    def list_alert_rows(
        self,
        *,
        risk_level: RiskLevel | None = None,
        status: AlertStatus | Literal["handled"] | None = None,
        category: str | None = None,
        symbol: str | None = None,
        portfolio_id: str | None = None,
        alert_id: str | None = None,
        urgent_first: bool = False,
        limit: int = 100,
        simulated: bool = True,
    ) -> list[dict[str, Any]]:
        """Alerts with their source category, in one query."""
        sql = (
            f"SELECT a.payload, a.owner, {_CATEGORY} AS category, "
            f"{_SIMULATED} AS simulated FROM {_JOINED} WHERE {_VISIBLE}"
        )
        args: list[Any] = [*self._visible_args]
        for column, value in (
            ("a.risk_level", risk_level),
            ("a.status", status if status != "handled" else None),
            (_CATEGORY, category),
            ("a.symbol", symbol.strip().upper() if symbol else None),
            ("a.alert_id", alert_id),
        ):
            if value:
                sql += f" AND {column} = ?"
                args.append(value)
        if status == "handled":
            sql += " AND a.status != 'pending'"
        if not simulated:
            sql += f" AND NOT {_SIMULATED}"
        sql += f" ORDER BY {_URGENT if urgent_first else 'a.created_at DESC, a.alert_id DESC'}"
        out: list[dict[str, Any]] = []
        for r in self._query(sql, tuple(args)):
            alert = RiskAlert.model_validate_json(r["payload"])
            if portfolio_id and not any(
                h.portfolio_id == portfolio_id for h in alert.affected_holdings
            ):
                continue
            out.append(
                {
                    "alert": alert,
                    "category": r["category"],
                    "is_simulated": bool(r["simulated"]),
                    "private": r["owner"] != "",
                }
            )
            if len(out) >= limit:
                break
        return out

    def category_counts(self, simulated: bool = True) -> dict[str, int]:
        rows = self._query(
            f"SELECT {_CATEGORY} AS category, COUNT(*) AS n FROM {_JOINED} "
            f"WHERE {_VISIBLE}{'' if simulated else f' AND NOT {_SIMULATED}'} GROUP BY 1",
            self._visible_args,
        )
        return {r["category"]: int(r["n"]) for r in rows}

    def list_unpushed_alerts(
        self, levels: tuple[RiskLevel, ...] = ("HIGH", "MEDIUM")
    ) -> list[RiskAlert]:
        """找出尚未成功推送（无 sent/dry_run 记录）的指定级别预警，用于中断后自动补推。"""
        placeholders = ",".join("?" for _ in levels)
        rows = self._query(
            f"SELECT a.payload FROM alerts a "
            f"WHERE a.owner = '' AND a.status = 'pending' AND a.risk_level IN ({placeholders}) "
            "AND substr(a.event_id, 1, ?) != ? "
            # Bank records are simulated or a person's own import: neither leaves the machine.
            "AND NOT EXISTS (SELECT 1 FROM events e WHERE e.event_id = a.event_id "
            "  AND e.event_type = 'suspicious_transaction') "
            "AND NOT EXISTS ("
            "  SELECT 1 FROM push_logs p "
            "  WHERE p.alert_id = a.alert_id AND p.status IN ('sent', 'dry_run')"
            ") "
            "ORDER BY a.created_at ASC, a.alert_id ASC",
            (*levels, len(RSS_EVENT_PREFIX), RSS_EVENT_PREFIX),
        )
        return [RiskAlert.model_validate_json(r["payload"]) for r in rows]

    def alert_counts(self) -> dict[str, int]:
        """Real alerts only; simulated cases are counted under `simulated`."""
        counts = {
            "HIGH": 0,
            "MEDIUM": 0,
            "LOW": 0,
            "pending": 0,
            "confirmed": 0,
            "ignored": 0,
            "simulated": 0,
        }
        for r in self._query(
            f"SELECT a.risk_level, a.status, {_SIMULATED} AS simulated, COUNT(*) AS n "
            f"FROM {_JOINED} WHERE {_VISIBLE} GROUP BY 1, 2, 3",
            self._visible_args,
        ):
            for key in (
                ("simulated",) if r["simulated"] else (r["risk_level"], r["status"])
            ):
                counts[key] += int(r["n"])
        return counts

    def get_alert_detail(self, alert_id: str) -> dict[str, Any] | None:
        rows = self.list_alert_rows(alert_id=alert_id)
        if not rows:
            return None
        alert = rows[0]["alert"]
        event = self.get_event(alert.event_id)
        push_logs = self.list_push_logs(alert_id=alert.alert_id)
        # A private copy of a patrol alert: the push was made for the original.
        tail = owner_suffix(self.owner)
        if tail and rows[0]["private"] and alert.alert_id.endswith(tail):
            push_logs += self.list_push_logs(alert.alert_id.removesuffix(tail))
        return {
            **rows[0],
            "event": event,
            "push_logs": push_logs,
        }

    def own_copy(self, alert_id: str) -> RiskAlert | None:
        """This account's own copy of a shared alert, so that a consultation may use private
        data. The shared alert stays as it is for everybody else."""
        tail = owner_suffix(self.owner)
        event = None
        shared = self.get_alert(alert_id)
        if shared is not None:
            event = self.get_event(shared.event_id)
        if not tail or shared is None or event is None:
            return None
        event = event.model_copy(update={"event_id": event.event_id + tail})
        self.save_event(event)
        copy = shared.model_copy(
            update={
                "alert_id": shared.alert_id + tail,
                "event_id": event.event_id,
            }
        )
        self.save_alert(copy)
        return copy

    def forget_imported(self, keep: set[str]) -> None:
        """Drop open alerts of imported records that no longer exist. Decided ones stay."""
        rows = self._query(
            f"SELECT a.event_id FROM {_JOINED} WHERE a.owner = ? "
            "AND json_extract(e.payload, '$.raw_data.imported') = 1",
            (self.owner,),
        )
        self.forget_open({r["event_id"] for r in rows} - keep)

    def forget_open(self, event_ids: set[str]) -> None:
        """Drop these events of this account as far as nobody has decided about them."""
        for event_id in event_ids:
            cur = self._exec(
                "DELETE FROM alerts WHERE owner = ? AND event_id = ? AND status = 'pending'",
                (self.owner, event_id),
            )
            if cur.rowcount:
                self._exec(
                    "DELETE FROM events WHERE event_id = ? AND owner = ?",
                    (event_id, self.owner),
                )

    def confirm_alert(
        self,
        alert_id: str,
        *,
        checked_item_ids: list[str] | None = None,
        operator: str = "风控经理",
        note: str = "",
        resolved_at: str | None = None,
    ) -> RiskAlert | None:
        return self.resolve(
            alert_id,
            ResolutionRecord(
                action="confirmed",
                operator=operator.strip() or "风控经理",
                checked_item_ids=list(checked_item_ids or []),
                note=note.strip(),
                resolved_at=resolved_at or _now_iso(),
            ),
        )

    def ignore_alert(
        self,
        alert_id: str,
        *,
        reason: str = "",
        operator: str = "风控经理",
        resolved_at: str | None = None,
    ) -> RiskAlert | None:
        return self.resolve(
            alert_id,
            ResolutionRecord(
                action="ignored",
                operator=operator.strip() or "风控经理",
                reason=reason.strip(),
                resolved_at=resolved_at or _now_iso(),
            ),
        )

    def resolve(self, alert_id: str, record: ResolutionRecord) -> RiskAlert | None:
        """Write a human decision. Patrol alerts are shared: every account may handle them."""
        alert = self.get_alert(alert_id)
        if alert is None:
            return None
        checked = set(record.checked_item_ids)
        for item in alert.human_confirm_items:
            item.checked = item.id in checked
        alert.status = record.action
        alert.resolution = record
        cur = self._exec(
            "UPDATE alerts SET status = ?, payload = ? "
            "WHERE alert_id = ? AND owner IN ('', ?)",
            (alert.status, alert.model_dump_json(), alert.alert_id, self.owner),
        )
        return alert if cur.rowcount else None

    # ───────────────────────── Push Logs ─────────────────────────
    def record_push_log(self, log: PushLog) -> bool:
        """写入推送日志；先前为 failed 时允许重试更新，先前为 dry_run 时允许升级为真实推送状态。"""
        existing = self._query(
            "SELECT status FROM push_logs WHERE push_id = ?", (log.push_id,)
        )
        if existing:
            prev_status = existing[0]["status"]
            if prev_status == "sent":
                return False
            if prev_status == "dry_run" and log.status == "dry_run":
                return False
            self._exec(
                "UPDATE push_logs SET status = ?, sent_at = ?, payload = ? WHERE push_id = ?",
                (log.status, log.sent_at, log.model_dump_json(), log.push_id),
            )
            return True

        cur = self._exec(
            "INSERT OR IGNORE INTO push_logs "
            "(push_id, alert_id, channel, risk_level, status, sent_at, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                log.push_id,
                log.alert_id,
                log.channel,
                log.risk_level,
                log.status,
                log.sent_at,
                log.model_dump_json(),
            ),
        )
        return bool(cur.rowcount)

    def has_pushed(self, alert_id: str, channel: str, *, dry_run: bool = False) -> bool:
        statuses = ("sent", "dry_run") if dry_run else ("sent",)
        placeholders = ",".join("?" for _ in statuses)
        rows = self._query(
            f"SELECT 1 FROM push_logs WHERE alert_id = ? AND channel = ? "
            f"AND status IN ({placeholders}) LIMIT 1",
            (alert_id, channel, *statuses),
        )
        return bool(rows)

    def list_push_logs(self, alert_id: str | None = None) -> list[PushLog]:
        sql = "SELECT payload FROM push_logs"
        args: list[Any] = []
        if alert_id:
            sql += " WHERE alert_id = ?"
            args.append(alert_id)
        sql += " ORDER BY sent_at ASC, push_id ASC"
        return [
            PushLog.model_validate_json(r["payload"])
            for r in self._query(sql, tuple(args))
        ]

    # ───────────────────────── Runs & Checkpoints ─────────────────────────
    def start_run(
        self,
        run_id: str,
        *,
        mode: str,
        target_day: str | None = None,
        stage: str = "fetch",
        started_at: str | None = None,
    ) -> dict[str, Any]:
        ts = started_at or _now_iso()
        self._exec(
            "INSERT OR REPLACE INTO sentinel_runs "
            "(run_id, mode, target_day, started_at, updated_at, finished_at, status, stage, "
            "pending_event_ids, processed_event_ids, failed_symbols, error) "
            "VALUES (?, ?, ?, ?, ?, NULL, 'running', ?, '[]', '[]', '[]', NULL)",
            (run_id, mode, target_day, ts, ts, stage),
        )
        run = self.get_run(run_id)
        assert run is not None
        return run

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        rows = self._query("SELECT * FROM sentinel_runs WHERE run_id = ?", (run_id,))
        return _row_to_run(rows[0]) if rows else None

    def update_run_checkpoint(
        self,
        run_id: str,
        *,
        stage: str | None = None,
        pending_event_ids: list[str] | None = None,
        processed_event_ids: list[str] | None = None,
        failed_symbols: list[str] | None = None,
        failed_sources: list[dict] | None = None,
        market_quotes: list[dict] | None = None,
        error: str | None = None,
    ) -> None:
        cur_run = self.get_run(run_id)
        if cur_run is None:
            return
        self._exec(
            "UPDATE sentinel_runs SET updated_at = ?, stage = ?, "
            "pending_event_ids = ?, processed_event_ids = ?, failed_symbols = ?, failed_sources = ?, market_quotes = ?, error = ? "
            "WHERE run_id = ?",
            (
                _now_iso(),
                stage if stage is not None else cur_run["stage"],
                json.dumps(
                    pending_event_ids
                    if pending_event_ids is not None
                    else cur_run["pending_event_ids"],
                    ensure_ascii=False,
                ),
                json.dumps(
                    processed_event_ids
                    if processed_event_ids is not None
                    else cur_run["processed_event_ids"],
                    ensure_ascii=False,
                ),
                json.dumps(
                    failed_symbols
                    if failed_symbols is not None
                    else cur_run["failed_symbols"],
                    ensure_ascii=False,
                ),
                json.dumps(
                    failed_sources
                    if failed_sources is not None
                    else cur_run["failed_sources"],
                    ensure_ascii=False,
                ),
                json.dumps(
                    market_quotes
                    if market_quotes is not None
                    else cur_run["market_quotes"],
                    ensure_ascii=False,
                ),
                error if error is not None else cur_run["error"],
                run_id,
            ),
        )

    def finish_run(
        self,
        run_id: str,
        status: RunStatus,
        *,
        stage: str = "done",
        error: str | None = None,
    ) -> None:
        ts = _now_iso()
        self._exec(
            "UPDATE sentinel_runs SET updated_at = ?, finished_at = ?, status = ?, stage = ?, error = ? "
            "WHERE run_id = ?",
            (ts, ts, status, stage, error, run_id),
        )

    def get_incomplete_runs(self) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM sentinel_runs WHERE status IN ('running', 'failed') "
            "ORDER BY started_at ASC, run_id ASC"
        )
        return [_row_to_run(r) for r in rows]

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM sentinel_runs ORDER BY started_at DESC, run_id DESC LIMIT ?",
            (limit,),
        )
        return [_row_to_run(r) for r in rows]
