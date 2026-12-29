"""会话持久化：按 thread_id 保存主 agent 的消息历史（多轮对话 / 澄清后续接）。

每次运行追加一行（该次运行新增的消息，用 Pydantic AI 的 ModelMessagesTypeAdapter 序列化），
读取时取最近 N 次运行，保证取出来的历史总是从完整的一轮开始。
scope（= user_id）不同视为不同会话，避免串号。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import aiosqlite
from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

DEFAULT_MAX_RUNS = 6


def default_db_path() -> str:
    explicit = os.getenv("FINGENT_AGENTIC_DB")
    if explicit:
        return explicit
    memory_db = os.getenv("FINGENT_MEMORY_DB")
    base = (
        Path(memory_db).parent
        if memory_db
        else Path(__file__).resolve().parents[2] / "memory"
    )
    return str(base / "agentic_conversations.db")


class MessageStore(Protocol):
    async def load(
        self, thread_id: str, scope: str = "anonymous"
    ) -> List[ModelMessage]: ...

    async def append(
        self, thread_id: str, messages: Sequence[ModelMessage], scope: str = "anonymous"
    ) -> None: ...

    async def clear(self, thread_id: str, scope: str = "anonymous") -> None: ...


class InMemoryMessageStore:
    def __init__(self, max_runs: int = DEFAULT_MAX_RUNS):
        self.max_runs = max_runs
        self._runs: Dict[Tuple[str, str], List[bytes]] = {}

    async def load(
        self, thread_id: str, scope: str = "anonymous"
    ) -> List[ModelMessage]:
        out: List[ModelMessage] = []
        for blob in self._runs.get((scope, thread_id), [])[-self.max_runs :]:
            out.extend(ModelMessagesTypeAdapter.validate_json(blob))
        return out

    async def append(
        self, thread_id: str, messages: Sequence[ModelMessage], scope: str = "anonymous"
    ) -> None:
        if messages:
            self._runs.setdefault((scope, thread_id), []).append(
                ModelMessagesTypeAdapter.dump_json(list(messages))
            )

    async def clear(self, thread_id: str, scope: str = "anonymous") -> None:
        self._runs.pop((scope, thread_id), None)


class SqliteMessageStore:
    def __init__(self, db_path: Optional[str] = None, max_runs: int = DEFAULT_MAX_RUNS):
        self.db_path = db_path or default_db_path()
        self.max_runs = max_runs
        self._ready = False

    async def _ensure(self, db: aiosqlite.Connection) -> None:
        if self._ready:
            return
        await db.execute(
            """CREATE TABLE IF NOT EXISTS agentic_runs (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   scope TEXT NOT NULL,
                   thread_id TEXT NOT NULL,
                   created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                   messages BLOB NOT NULL
               )"""
        )
        await db.execute(
            "CREATE INDEX IF NOT EXISTS idx_agentic_runs_thread ON agentic_runs(scope, thread_id, id)"
        )
        await db.commit()
        self._ready = True

    def _connect(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        return aiosqlite.connect(self.db_path)

    async def load(
        self, thread_id: str, scope: str = "anonymous"
    ) -> List[ModelMessage]:
        async with self._connect() as db:
            await self._ensure(db)
            cur = await db.execute(
                "SELECT messages FROM agentic_runs WHERE scope=? AND thread_id=? ORDER BY id DESC LIMIT ?",
                (scope, thread_id, self.max_runs),
            )
            rows = await cur.fetchall()
        out: List[ModelMessage] = []
        for (blob,) in reversed(list(rows)):
            try:
                out.extend(ModelMessagesTypeAdapter.validate_json(blob))
            except ValidationError:
                # Written by another library version; losing one old turn beats failing every new one.
                print(f"│  ⚠️ 会话 {thread_id} 有一轮历史读不出来，已跳过")
        return out

    async def append(
        self, thread_id: str, messages: Sequence[ModelMessage], scope: str = "anonymous"
    ) -> None:
        if not messages:
            return
        async with self._connect() as db:
            await self._ensure(db)
            await db.execute(
                "INSERT INTO agentic_runs(scope, thread_id, messages) VALUES (?,?,?)",
                (scope, thread_id, ModelMessagesTypeAdapter.dump_json(list(messages))),
            )
            await db.commit()

    async def clear(self, thread_id: str, scope: str = "anonymous") -> None:
        async with self._connect() as db:
            await self._ensure(db)
            await db.execute(
                "DELETE FROM agentic_runs WHERE scope=? AND thread_id=?",
                (scope, thread_id),
            )
            await db.commit()
