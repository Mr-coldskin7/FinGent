"""Data of the website's risk page: the simulated bank case and the public feeds.

uv run python scripts/export_risk_page.py --aml Frontend/src/site/aml-demo.json
uv run python scripts/export_risk_page.py --rss Frontend/public/rss.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Sentinel.news_monitor import SHANGHAI
from Sentinel.rss import (
    FeedError,
    as_public,
    fetch_feed,
    suggested_feeds,
)
from Sentinel.suspicious_tx import (
    detect_suspicious_cases,
    get_simulated_transactions,
    list_rule_definitions,
)

PER_FEED = 15
AML_DETECTED_AT = "2026-04-15T17:00:00+08:00"


def aml_demo() -> dict[str, Any]:
    """The same answer as GET /api/v1/aml/demo before anybody has reviewed a case."""
    transactions = get_simulated_transactions()
    cases = detect_suspicious_cases(transactions, detected_at=AML_DETECTED_AT)
    return {
        "success": True,
        "rules": list_rule_definitions(),
        "transactions": [t.model_dump(mode="json") for t in transactions],
        "cases": [c.model_dump(mode="json") for c in cases],
    }


async def rss_snapshot(previous: dict[str, Any]) -> dict[str, Any]:
    """A feed that cannot be read keeps its older items and is marked."""
    now = datetime.now(SHANGHAI).isoformat(timespec="seconds")
    before = {f["url"]: f for f in previous.get("feeds", [])}

    async def one(feed: dict[str, str]) -> dict[str, Any]:
        try:
            items = [as_public(i) for i in (await fetch_feed(feed["url"])).items]
            return {**feed, "ok": True, "read_at": now, "items": items[:PER_FEED]}
        except FeedError as e:
            print(f"{feed['name_en']}: {e}", file=sys.stderr)
            old = before.get(feed["url"], {})
            return {
                **feed,
                "ok": False,
                "read_at": old.get("read_at"),
                "items": old.get("items", []),
            }

    feeds = await asyncio.gather(*(one(f) for f in suggested_feeds()))
    return {"schema_version": "1.0", "checked_at": now, "feeds": list(feeds)}


def write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aml", type=Path)
    parser.add_argument("--rss", type=Path)
    args = parser.parse_args()
    if args.aml:
        write(args.aml, aml_demo())
    if args.rss:
        old = json.loads(args.rss.read_text("utf-8")) if args.rss.is_file() else {}
        data = asyncio.run(rss_snapshot(old))
        print(f"{sum(f['ok'] for f in data['feeds'])}/{len(data['feeds'])} feeds read")
        write(args.rss, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
