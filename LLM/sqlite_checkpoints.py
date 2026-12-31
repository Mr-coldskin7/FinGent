"""LangGraph checkpoints in a local SQLite file, so a restart does not lose them."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any, AsyncIterator

from langgraph.checkpoint.sqlite import SqliteSaver

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "memory" / "checkpoints.db"
KEEP_THREADS = 500  # every role of every run has a thread of its own


class LocalSaver(SqliteSaver):
    """`SqliteSaver` refuses async graphs and `AsyncSqliteSaver` belongs to one event loop.
    This one runs the locked, synchronous calls in a thread."""

    def __init__(self, path: Path = DEFAULT_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__(sqlite3.connect(path, check_same_thread=False, timeout=15))
        self.setup()
        self.trim()

    def trim(self, keep: int = KEEP_THREADS) -> None:
        # Checkpoint ids start with their time, so they sort by age.
        with self.cursor() as c:
            c.execute(
                "SELECT thread_id FROM checkpoints GROUP BY thread_id "
                "ORDER BY MAX(checkpoint_id) DESC LIMIT -1 OFFSET ?",
                (keep,),
            )
            old = [r[0] for r in c.fetchall()]
        for thread in old:
            self.delete_thread(thread)

    def forget(self, thread_id: str) -> None:
        """A conversation and the threads its roles worked in."""
        with self.cursor() as c:
            c.execute(
                "SELECT DISTINCT thread_id FROM checkpoints "
                "WHERE thread_id = ? OR substr(thread_id, 1, ?) = ?",
                (thread_id, len(thread_id) + 1, thread_id + "_"),
            )
            found = [r[0] for r in c.fetchall()]
        for thread in found:
            self.delete_thread(thread)

    async def aget_tuple(self, config: Any) -> Any:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(self, config: Any, **kwargs: Any) -> AsyncIterator[Any]:
        for found in await asyncio.to_thread(lambda: list(self.list(config, **kwargs))):
            yield found

    async def aput(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        return await asyncio.to_thread(
            self.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self, config: Any, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)
