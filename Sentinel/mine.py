"""What one person keeps an eye on besides stocks: topics such as 非农, and starred items."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field

from Sentinel.cn_feeds import SHANGHAI
from Sentinel.store import SentinelStore

MAX_TOPICS, MAX_STARS = 30, 500


class Star(BaseModel):
    """A copy of what was shown: news is deleted after a week, a star is not."""

    kind: Literal["news", "indicator", "release", "alert"]
    key: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=400)
    source: str = Field(default="", max_length=100)
    url: str = Field(default="", max_length=1000, pattern=r"^(https?://.*)?$")
    at: str = Field(default="", max_length=40)


# Kinds of news a person can switch on and off, for the start page and for the push.
NewsKind = Literal[
    "starred",
    "holding",
    "wanted",
    "利率",
    "通胀",
    "就业",
    "流动性",
    "贸易",
    "marked",
]
NEWS_KINDS: list[NewsKind] = list(get_args(NewsKind))


def _demo_default() -> bool:
    return os.environ.get("FINGENT_DEMO_DATA", "").strip().lower() in ("1", "true")


class Preferences(BaseModel):
    home_news: list[NewsKind] = Field(default_factory=lambda: [*NEWS_KINDS])
    home_alerts: bool = True
    home_release: bool = True
    home_indicators: list[str] = Field(default_factory=list, max_length=12)
    push_news: list[NewsKind] = Field(
        default_factory=lambda: [k for k in NEWS_KINDS if k != "starred"]
    )
    # Stocks the risk centre leaves alone; all others of the list are checked.
    risk_skip: list[str] = Field(default_factory=list, max_length=500)
    # Simulated bank cases and sample portfolios, for presentations only.
    demo_data: bool = Field(default_factory=_demo_default)
    # Keep every step of each question and consultation, see LLM/run_log.py.
    save_runs: bool = True


class MineStore:
    def __init__(self, owner: str = "") -> None:
        self.owner = owner
        self.db = SentinelStore()
        self.db._exec(
            "CREATE TABLE IF NOT EXISTS topics (owner TEXT NOT NULL, word TEXT NOT NULL, "
            "added_at TEXT NOT NULL, PRIMARY KEY (owner, word))"
        )
        self.db._exec(
            "CREATE TABLE IF NOT EXISTS stars (owner TEXT NOT NULL, kind TEXT NOT NULL, "
            "key TEXT NOT NULL, added_at TEXT NOT NULL, payload TEXT NOT NULL, "
            "PRIMARY KEY (owner, kind, key))"
        )

        self.db._exec(
            "CREATE TABLE IF NOT EXISTS preferences (owner TEXT PRIMARY KEY, "
            "payload TEXT NOT NULL)"
        )

    def preferences(self) -> Preferences:
        rows = self.db._query(
            "SELECT payload FROM preferences WHERE owner = ?", (self.owner,)
        )
        if not rows:
            return Preferences()
        return Preferences.model_validate_json(rows[0]["payload"])

    def prefer(self, changes: dict[str, Any]) -> Preferences:
        """Change some of them; the others stay."""
        new = Preferences.model_validate({**self.preferences().model_dump(), **changes})
        self.db._exec(
            "INSERT OR REPLACE INTO preferences VALUES (?, ?)",
            (self.owner, new.model_dump_json()),
        )
        return new

    def topics(self) -> list[str]:
        rows = self.db._query(
            "SELECT word FROM topics WHERE owner = ? ORDER BY added_at, word",
            (self.owner,),
        )
        return [r["word"] for r in rows]

    def follow(self, word: str) -> bool:
        """False when the list is full."""
        if word in self.topics():
            return True
        return bool(
            self.db._exec(
                "INSERT INTO topics SELECT ?, ?, ? "
                "WHERE (SELECT COUNT(*) FROM topics WHERE owner = ?) < ?",
                (self.owner, word, _now(), self.owner, MAX_TOPICS),
            ).rowcount
        )

    def unfollow(self, word: str) -> None:
        self.db._exec(
            "DELETE FROM topics WHERE owner = ? AND word = ?", (self.owner, word)
        )

    def stars(self) -> list[dict[str, Any]]:
        rows = self.db._query(
            "SELECT payload, added_at FROM stars WHERE owner = ? "
            "ORDER BY added_at DESC, key",
            (self.owner,),
        )
        return [
            {
                **Star.model_validate_json(r["payload"]).model_dump(),
                "added_at": r["added_at"],
            }
            for r in rows
        ]

    def star(self, item: Star) -> bool:
        """False when the list is full."""
        return bool(
            self.db._exec(
                "INSERT OR REPLACE INTO stars SELECT ?, ?, ?, ?, ? "
                "WHERE (SELECT COUNT(*) FROM stars WHERE owner = ?) < ?",
                (
                    self.owner,
                    item.kind,
                    item.key,
                    _now(),
                    item.model_dump_json(),
                    self.owner,
                    MAX_STARS,
                ),
            ).rowcount
        )

    def unstar(self, kind: str, key: str) -> None:
        self.db._exec(
            "DELETE FROM stars WHERE owner = ? AND kind = ? AND key = ?",
            (self.owner, kind, key),
        )


def _now() -> str:
    return datetime.now(SHANGHAI).isoformat(timespec="microseconds")
