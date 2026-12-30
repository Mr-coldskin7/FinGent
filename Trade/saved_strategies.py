"""Where people's own strategies are kept: next to their chats and backtests."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from Data.history import get_history
from Trade.rules import RuleSpec, strategy_class
from Trade.strategies import Strategy, describe_strategy

KIND, PREFIX = "strategy", "own_"
MAX_PER_USER = 50


def _spec(strategy_id: str, user: str) -> Optional[RuleSpec]:
    found = get_history().get(KIND, strategy_id, user)
    # Every save adds an item; the last one is current.
    return RuleSpec.model_validate(found["items"][-1]["spec"]) if found else None


def find(name: str, user: str) -> Optional[type[Strategy]]:
    """The saved strategy behind a name; None when the name is a built-in one."""
    if not name.startswith(PREFIX):
        return None
    spec = _spec(name, user)
    if spec is None:
        raise ValueError("这个策略不存在，可能已经删除")
    return strategy_class(spec, name)


def list_all(user: str) -> list[dict[str, Any]]:
    out = []
    for row in reversed(get_history().list(KIND, user, MAX_PER_USER)):
        try:
            if spec := _spec(row["id"], user):
                out.append(
                    describe_strategy(strategy_class(spec, row["id"]))
                    | {
                        "own": True,
                        "spec": spec.model_dump(exclude_none=True),
                        "lines": {k: spec.lines(k) for k in ("zh", "en")},
                    }
                )
        except ValueError as e:  # saved by a version with other rules
            print(f"⚠️ 跳过读不懂的策略 {row['id']}: {str(e)[:200]}")
    return out


def save(spec: RuleSpec, user: str, strategy_id: Optional[str] = None) -> str:
    if strategy_id is None:
        if len(get_history().list(KIND, user, MAX_PER_USER)) >= MAX_PER_USER:
            raise ValueError(f"最多保存 {MAX_PER_USER} 个策略，请先删除不用的")
        strategy_id = PREFIX + uuid.uuid4().hex[:12]
    elif _spec(strategy_id, user) is None:
        raise ValueError("这个策略不存在，可能已经删除")
    body = {"spec": spec.model_dump(exclude_none=True)}
    get_history().add(KIND, strategy_id, spec.name, body, user)
    return strategy_id


def remove(strategy_id: str, user: str) -> bool:
    return get_history().remove(KIND, strategy_id, user)
