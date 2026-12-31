"""Finished chats and backtests, kept in any SQL database.

`FINGENT_DATABASE_URL` picks the database; without it a local SQLite file is used. SQLAlchemy
speaks the dialect, so MySQL only needs its driver:

    uv sync --group mysql
    FINGENT_DATABASE_URL=mysql+pymysql://user@host:3306/fingent?charset=utf8mb4

A password goes after the user name, separated by a colon.

This is a plain record of what was shown to the user. It is separate from the LangGraph
checkpointer, which holds the agents' working state.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import (
    Column,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    event,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "memory" / "history.db"
MAX_TITLE = 200

_meta = MetaData()
_opts: dict[str, Any] = {"mysql_charset": "utf8mb4", "mysql_engine": "InnoDB"}
_records = Table(
    "fingent_records",
    _meta,
    Column("id", String(64), primary_key=True),
    Column("kind", String(16), nullable=False),  # chat | backtest
    Column("user_id", String(64), nullable=False),
    Column("title", String(MAX_TITLE), nullable=False),
    Column("created_at", String(32), nullable=False),  # UTC, ISO 8601
    Column("updated_at", String(32), nullable=False),
    Index("ix_fingent_records_list", "kind", "user_id", "updated_at"),
    **_opts,
)
_items = Table(
    "fingent_record_items",
    _meta,
    Column("seq", Integer, primary_key=True, autoincrement=True),
    Column("record_id", String(64), nullable=False, index=True),
    Column("created_at", String(32), nullable=False),
    # A backtest over several years is larger than MySQL's 64 KB TEXT.
    Column("body", Text().with_variant(LONGTEXT, "mysql"), nullable=False),
    **_opts,
)


def database_url() -> str:
    url = os.environ.get("FINGENT_DATABASE_URL", "").strip()
    return url or f"sqlite:///{DEFAULT_PATH}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class History:
    """One conversation or backtest is a record; each answer or result in it is an item."""

    def __init__(self, url: Optional[str] = None) -> None:
        parsed = make_url(url or database_url())
        kwargs: dict[str, Any] = {"pool_pre_ping": True}
        if parsed.get_backend_name() == "sqlite":
            if parsed.database and parsed.database != ":memory:":
                Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
            kwargs["connect_args"] = {"timeout": 15}
        elif parsed.get_backend_name() == "mysql":
            kwargs |= {"pool_recycle": 1800, "connect_args": {"connect_timeout": 5}}
        self.engine = create_engine(parsed, **kwargs)
        if parsed.get_backend_name() == "sqlite":
            event.listen(self.engine, "connect", _sqlite_pragmas)
        _meta.create_all(self.engine)

    def add(
        self, kind: str, record_id: str, title: str, body: Any, user_id: str = ""
    ) -> None:
        """Append an item, creating the record on first use. The first title stays."""
        now = _now()
        row = {
            "id": record_id,
            "kind": kind,
            "user_id": user_id,
            "title": (" ".join(title.split()) or kind)[:MAX_TITLE],
            "created_at": now,
            "updated_at": now,
        }
        text = json.dumps(body, ensure_ascii=False, default=str)
        try:
            with self.engine.begin() as c:
                c.execute(insert(_records).values(row))
        except IntegrityError:
            pass  # a later turn of the same conversation
        with self.engine.begin() as c:
            owned = c.execute(
                update(_records)
                .where(
                    _records.c.id == record_id,
                    _records.c.kind == kind,
                    _records.c.user_id == user_id,
                )
                .values(updated_at=now)
            )
            if owned.rowcount == 0 and not self._exists(c, kind, record_id, user_id):
                raise ValueError("this record belongs to someone else")
            c.execute(
                insert(_items).values(record_id=record_id, created_at=now, body=text)
            )

    @staticmethod
    def _exists(c: Any, kind: str, record_id: str, user_id: str) -> bool:
        # MySQL reports 0 rows when the timestamp did not change.
        return (
            c.execute(
                select(_records.c.id).where(
                    _records.c.id == record_id,
                    _records.c.kind == kind,
                    _records.c.user_id == user_id,
                )
            ).first()
            is not None
        )

    def list(self, kind: str, user_id: str = "", limit: int = 50) -> list[dict]:
        query = (
            select(
                _records.c.id,
                _records.c.title,
                _records.c.created_at,
                _records.c.updated_at,
            )
            .where(_records.c.kind == kind, _records.c.user_id == user_id)
            .order_by(_records.c.updated_at.desc())
            .limit(limit)
        )
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(query).mappings()]

    def list_with_first(self, kind: str, user_id: str, limit: int) -> list[dict]:
        """Like `list`, each row merged with the first item of the record."""
        first = (
            select(_items.c.record_id, func.min(_items.c.seq).label("seq"))
            .group_by(_items.c.record_id)
            .subquery()
        )
        query = (
            select(
                _records.c.id, _records.c.title, _records.c.created_at, _items.c.body
            )
            .join(first, first.c.record_id == _records.c.id)
            .join(_items, _items.c.seq == first.c.seq)
            .where(_records.c.kind == kind, _records.c.user_id == user_id)
            .order_by(_records.c.created_at.desc())
            .limit(limit)
        )
        with self.engine.connect() as c:
            rows = c.execute(query).all()
        return [
            {**json.loads(body), "id": rid, "title": title, "created_at": at}
            for rid, title, at, body in rows
        ]

    def trim(self, kind: str, user_id: str, keep: int) -> None:
        """Delete all but the newest `keep` records."""
        query = (
            select(_records.c.id)
            .where(_records.c.kind == kind, _records.c.user_id == user_id)
            .order_by(_records.c.created_at.desc(), _records.c.id.desc())
            .offset(keep)
            .limit(1000)  # MySQL has no OFFSET without LIMIT
        )
        with self.engine.begin() as c:
            old = [r[0] for r in c.execute(query)]
            if old:
                c.execute(delete(_items).where(_items.c.record_id.in_(old)))
                c.execute(delete(_records).where(_records.c.id.in_(old)))

    def get(self, kind: str, record_id: str, user_id: str = "") -> Optional[dict]:
        with self.engine.connect() as c:
            head = (
                c.execute(
                    select(_records).where(
                        _records.c.id == record_id,
                        _records.c.kind == kind,
                        _records.c.user_id == user_id,
                    )
                )
                .mappings()
                .first()
            )
            if head is None:
                return None
            rows = c.execute(
                select(_items.c.created_at, _items.c.body)
                .where(_items.c.record_id == record_id)
                .order_by(_items.c.seq)
            ).all()
        items = [{"created_at": at, **json.loads(body)} for at, body in rows]
        return {**head, "items": items}

    def remove(self, kind: str, record_id: str, user_id: str = "") -> bool:
        with self.engine.begin() as c:
            gone = c.execute(
                delete(_records).where(
                    _records.c.id == record_id,
                    _records.c.kind == kind,
                    _records.c.user_id == user_id,
                )
            )
            if gone.rowcount:
                c.execute(delete(_items).where(_items.c.record_id == record_id))
            return bool(gone.rowcount)


def _sqlite_pragmas(connection: Any, _record: Any) -> None:
    cursor = connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()


_lock = threading.Lock()
_current: Optional[tuple[str, History]] = None


def get_history() -> History:
    """The shared store; follows FINGENT_DATABASE_URL when the settings page changes it."""
    global _current
    url = database_url()
    with _lock:
        if _current is None or _current[0] != url:
            old, _current = _current, (url, History(url))
            if old:
                old[1].engine.dispose()
        return _current[1]


def owner_of(kind: str, record_id: str) -> Optional[str]:
    """Whose record this is; None when there is none, or no database to ask."""
    query = select(_records.c.user_id).where(
        _records.c.id == record_id, _records.c.kind == kind
    )
    try:
        with get_history().engine.connect() as c:
            return c.execute(query).scalar()
    except SQLAlchemyError:
        return None


def trim(kind: str, user_id: str, keep: int) -> None:
    try:
        get_history().trim(kind, user_id, keep)
    except Exception as e:
        print(f"⚠️ 旧记录没有清理: {type(e).__name__}: {str(e)[:200]}")


def save(kind: str, record_id: str, title: str, body: Any, user_id: str = "") -> None:
    """Best effort: a database that is down must not lose the answer on screen."""
    try:
        get_history().add(kind, record_id, title, body, user_id)
    except Exception as e:
        print(f"⚠️ 历史记录没有保存: {type(e).__name__}: {str(e)[:200]}")
