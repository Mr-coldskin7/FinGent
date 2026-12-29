"""Turn one run into an observation and grade it. Pure functions, no model judge."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from Eval.reliability import VALID_VOTES, classify_route


def observe(
    result: Optional[Dict[str, Any]],
    events: List[Dict[str, Any]],
    calls: List[Dict[str, Any]],
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Same shape for both engines."""
    result = result or {}
    reports: Dict[str, Any] = result.get("agent_results") or {}
    status = result.get("status")
    if error is None and status in (None, "error"):
        error = str(result.get("error") or "engine returned status=error")
    decision = result.get("final_decision") or {}
    final_vote = decision.get("final_vote")
    if final_vote is None and reports:
        final_vote = next(iter(reports.values())).get("vote")
    cited = {"valid": [], "invalid": []}
    for report in reports.values():
        found = report.get("citations") or {}
        cited["valid"] += found.get("valid") or []
        cited["invalid"] += found.get("invalid") or []
    route = (result.get("route_info") or {}).get("mode") or classify_route(events)
    return {
        "error": error,
        "status": status,
        "route": route,
        # "morefit#t2" is a second task of the same role in the agentic engine.
        "roles": sorted({name.split("#")[0] for name in reports}),
        "votes": {
            name: {
                "vote": r.get("vote"),
                "position": r.get("target_position_pct"),
                "confidence": r.get("confidence"),
                "degraded": bool(r.get("error") or r.get("parse_fallback")),
            }
            for name, r in reports.items()
        },
        "final_vote": final_vote,
        "calls": calls,
        "citations": cited,
        "text": "\n".join(
            [str(result.get("result") or "")]
            + [str(r.get("reason") or "") for r in reports.values()]
        ),
    }


def _unit(value: Any) -> bool:
    return isinstance(value, (int, float)) and 0 <= value <= 1


def _votes_ok(obs: Dict[str, Any]) -> bool:
    return (
        bool(obs["votes"])
        and obs["final_vote"] in VALID_VOTES
        and all(
            v["vote"] in VALID_VOTES
            and not v["degraded"]
            and _unit(v["position"])
            and _unit(v["confidence"])
            for v in obs["votes"].values()
        )
    )


def _called(obs: Dict[str, Any], want: Dict[str, Any]) -> bool:
    return any(
        c["name"] in want["any_of"]
        and ("symbol" not in want or want["symbol"] in c["symbols"])
        for c in obs["calls"]
    )


def grade(expect: Dict[str, Any], obs: Dict[str, Any]) -> Dict[str, bool]:
    """One boolean per expectation in the task; an unknown expectation is an error, not a pass."""
    checks: Dict[str, bool] = {}
    for key, want in expect.items():
        if key in ("status", "route"):
            ok = obs[key] in want
        elif key == "roles_include":
            ok = set(want) <= set(obs["roles"])
        elif key == "roles_only":
            ok = set(want) == set(obs["roles"])
        elif key == "calls":
            ok = all(_called(obs, w) for w in want)
        elif key == "no_calls":
            ok = not obs["calls"]
        elif key == "votes":
            ok = _votes_ok(obs)
        elif key == "citations":
            ok = (
                len(obs["citations"]["valid"]) >= want["min_valid"]
                and len(obs["citations"]["invalid"]) <= want["max_invalid"]
            )
        elif key == "text_any":
            ok = any(re.search(p, obs["text"], re.I) for p in want)
        elif key == "text_none":
            ok = not any(re.search(p, obs["text"], re.I) for p in want)
        else:
            raise ValueError(f"unknown expectation: {key}")
        checks[key] = ok
    return checks
