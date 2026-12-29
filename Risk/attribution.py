"""Check the attribution agent's causes: a cause counts as supported only if its evidence
can be traced to something this run actually saw."""

from __future__ import annotations

from typing import Any, Iterable, Optional

from Risk.schemas import MarketEvent


def _clamp(v: Any, default: float = 0.5) -> float:
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return default


def check_causes(
    raw: Any,
    tool_outputs: Iterable[str],
    valid_citations: Iterable[str] = (),
    event: Optional[MarketEvent] = None,
) -> list[dict[str, Any]]:
    """Accepted evidence: a URL present in a tool result, a retrieved 10-K id such as E12,
    or EVENT (the event text / raw_data passed in). Anything else marks the cause unsupported."""
    seen = "\n".join(tool_outputs)
    # JSON-encoded tool results may escape slashes.
    seen = seen.replace("\\/", "/")
    cites = set(valid_citations)
    out: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not str(item.get("claim") or "").strip():
            continue
        refs_raw = item.get("evidence") or []
        refs = [
            str(r).strip().strip("[]")
            for r in (refs_raw if isinstance(refs_raw, list) else [refs_raw])
        ]
        refs = [r for r in refs if r]

        def ok(ref: str) -> bool:
            if ref.startswith("http"):
                return ref in seen or bool(event and ref == event.source_url)
            return ref in cites or (ref == "EVENT" and event is not None)

        out.append(
            {
                "claim": str(item["claim"]).strip(),
                "evidence": refs,
                "confidence": _clamp(item.get("confidence")),
                "supported": bool(refs) and all(ok(r) for r in refs),
            }
        )
    return out
