"""CLI: python -m Screener --preset momentum --market US --limit 5"""

from __future__ import annotations

import argparse
import asyncio
from typing import get_args

from pydantic import ValidationError

from Screener.criteria import Market, Preset, ScreenCriteria
from Screener.engine import screen


def main() -> None:
    p = argparse.ArgumentParser(prog="Screener", description="固定股票池筛选")
    p.add_argument("--preset", choices=get_args(Preset), default="balanced")
    p.add_argument("--market", choices=get_args(Market), default="US")
    p.add_argument("--sector", action="append", default=[], help="行业，可重复")
    p.add_argument("--exclude", action="append", default=[], help="排除代码，可重复")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--as-of", default=None, help="YYYY-MM-DD，只用该日及之前的数据")
    a = p.parse_args()
    try:
        criteria = ScreenCriteria(
            preset=a.preset,
            market=a.market,
            sectors=a.sector,
            exclude=a.exclude,
            limit=a.limit,
            as_of=a.as_of,
        )
    except ValidationError as e:
        p.error("；".join(err["msg"] for err in e.errors()))
    print(asyncio.run(screen(criteria)).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
