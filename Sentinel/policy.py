"""The rules of one account: grading, payment checks and bank transaction checks.

Saving never overwrites. Each save is a new version, and an alert says which one graded it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, Field

from Risk.policy import RULE_VERSION, ActiveRules, Grading
from Sentinel.payments import HK, PaymentRules
from Sentinel.store import SentinelStore
from Sentinel.suspicious_tx import AmlRuleConfig


class Policy(BaseModel):
    grading: Grading = Field(default_factory=Grading)
    payments: PaymentRules = Field(default_factory=PaymentRules)
    aml: AmlRuleConfig = Field(default_factory=AmlRuleConfig)


@dataclass(frozen=True)
class Saved:
    """Version 0 is the default that nobody has touched."""

    policy: Policy
    version: int = 0
    saved_at: str = ""


class PolicyStore:
    """One more table in the database of the sentinel."""

    def __init__(self, owner: str) -> None:
        self.owner = owner
        self.db = SentinelStore(owner=owner)
        self.db._exec(
            "CREATE TABLE IF NOT EXISTS policies (owner TEXT NOT NULL, "
            "version INTEGER NOT NULL, saved_at TEXT NOT NULL, policy TEXT NOT NULL, "
            "PRIMARY KEY (owner, version))"
        )

    def current(self) -> Saved:
        rows = self.db._query(
            "SELECT version, saved_at, policy FROM policies WHERE owner = ? "
            "ORDER BY version DESC LIMIT 1",
            (self.owner,),
        )
        if not rows:
            return Saved(Policy())
        r = rows[0]
        return Saved(
            Policy.model_validate_json(r["policy"]), r["version"], r["saved_at"]
        )

    def save(self, policy: Policy) -> Saved:
        self.db._exec(
            "INSERT INTO policies SELECT ?, COALESCE(MAX(version), 0) + 1, ?, ? "
            "FROM policies WHERE owner = ?",
            (
                self.owner,
                datetime.now(HK).isoformat(timespec="seconds"),
                policy.model_dump_json(),
                self.owner,
            ),
        )
        return self.current()

    def active(self) -> ActiveRules:
        """What a consultation grades with."""
        now = self.current()
        if now.policy.grading == Grading():
            return ActiveRules()
        return ActiveRules(
            now.policy.grading, f"{RULE_VERSION} 自定义第 {now.version} 版"
        )
