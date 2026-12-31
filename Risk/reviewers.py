"""The review roles: each is one SKILL.md that is used only by a batch review.

The files are the defaults. An account may change them or add its own; those copies live in the
database, so an update of the program never overwrites them. The answer format and the safety
rules are added by `Risk.review`, so an edited skill cannot break them.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, Field, field_validator

from LLM.registry import TOOL_CATALOG
from Risk.schemas import BEIJING
from Sentinel.store import SentinelStore

FOLDER = Path(__file__).parent / "review_skills"
# What a role is connected to. `check` reads the opinions about one matter, `chain` reads the
# results of all matters. A feed that a person added is `feed:<id>`: whoever reads the news
# reads it too, unless `-feed:<id>` says the connection was cut.
Cover = Annotated[
    str,
    Field(
        pattern=r"^(payment|transaction|news|filing|market|check|chain|-?feed:[\w-]{1,80})$"
    ),
]
_FRONT = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.S)
_ORDER = ("payment-review", "news-check", "filing-review", "portfolio-impact")


class ReviewSkill(BaseModel):
    name: str = Field(default="", max_length=60)
    label: str = Field(min_length=1, max_length=20)
    description: str = Field(default="", max_length=300)
    covers: list[Cover] = Field(default_factory=list, max_length=60)
    tools: list[str] = Field(default_factory=list, max_length=8)
    body: str = Field(min_length=1, max_length=8000)
    enabled: bool = True
    builtin: bool = False
    changed: bool = False

    @field_validator("label", "body")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("不能为空")
        return v.strip()

    @field_validator("tools")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        if lost := [t for t in v if t not in TOOL_CATALOG]:
            raise ValueError(f"没有这个工具：{'、'.join(lost)}")
        return list(dict.fromkeys(v))

    @property
    def last(self) -> int:
        """0 looks at sources, 1 checks the others, 2 reads the whole chain."""
        return 2 if "chain" in self.covers else int("check" in self.covers)

    def reads(self, kind: str) -> bool:
        if kind in self.covers:
            return True
        return (
            kind.startswith("feed:")
            and "news" in self.covers
            and f"-{kind}" not in self.covers
        )


def read_skill(path: Path) -> ReviewSkill:
    found = _FRONT.match(path.read_text(encoding="utf-8"))
    if not found:
        raise ValueError(f"{path} 没有 frontmatter")
    head = yaml.safe_load(found.group(1))
    return ReviewSkill(
        name=head["name"],
        label=head["label"],
        description=head["description"],
        covers=str(head["covers"]).split(),
        tools=str(head.get("allowed-tools") or "").split(),
        body=found.group(2),
        builtin=True,
    )


def defaults() -> dict[str, ReviewSkill]:
    found = [read_skill(p) for p in FOLDER.glob("*/SKILL.md")]
    found.sort(key=lambda s: (s.last, *(s.name != n for n in _ORDER)))
    return {s.name: s for s in found}


class SkillStore:
    """One more table in the database of the sentinel."""

    def __init__(self, owner: str) -> None:
        self.owner = owner
        self.db = SentinelStore(owner=owner)
        self.db._exec(
            "CREATE TABLE IF NOT EXISTS review_skills (owner TEXT NOT NULL, "
            "name TEXT NOT NULL, saved_at TEXT NOT NULL, skill TEXT NOT NULL, "
            "PRIMARY KEY (owner, name))"
        )

    def all(self) -> list[ReviewSkill]:
        found = defaults()
        for r in self.db._query(
            "SELECT name, skill FROM review_skills WHERE owner = ? ORDER BY saved_at",
            (self.owner,),
        ):
            mine = ReviewSkill.model_validate_json(r["skill"])
            mine.builtin = r["name"] in found
            mine.changed = mine.builtin
            found[r["name"]] = mine
        return sorted(found.values(), key=lambda s: s.last)

    def save(self, skill: ReviewSkill) -> ReviewSkill:
        known = {s.name for s in self.all()}
        if not skill.name:
            skill = skill.model_copy(update={"name": f"own-{uuid.uuid4().hex[:8]}"})
        elif skill.name not in known:
            raise KeyError(skill.name)
        plain = defaults().get(skill.name)
        same = {"builtin": True, "changed": False}
        if plain and skill.model_copy(update=same) == plain:
            self.forget(skill.name)  # back to the default by hand
            return plain
        self.db._exec(
            "INSERT OR REPLACE INTO review_skills VALUES (?, ?, ?, ?)",
            (
                self.owner,
                skill.name,
                datetime.now(BEIJING).isoformat(),
                skill.model_dump_json(),
            ),
        )
        return next(s for s in self.all() if s.name == skill.name)

    def forget(self, name: str) -> None:
        """A changed built-in role goes back to its file; an own role is gone."""
        self.db._exec(
            "DELETE FROM review_skills WHERE owner = ? AND name = ?", (self.owner, name)
        )
