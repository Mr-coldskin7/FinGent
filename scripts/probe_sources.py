"""Probe public feeds concurrently. Never include response text or headers in reports."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import httpx


class Source(NamedTuple):
    source_id: str
    name_zh: str
    name_en: str
    region: str
    category: str
    url: str


CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"
HKEX_SEARCH = "https://www1.hkexnews.hk/search/titlesearch.xhtml?lang=zh"
SOURCES = (
    Source(
        "yahoo_chart",
        "雅虎行情",
        "Yahoo Finance",
        "US",
        "market",
        CHART + "NVDA?range=5d&interval=1d",
    ),
    Source(
        "yahoo_crypto",
        "雅虎加密行情",
        "Yahoo Crypto",
        "CRYPTO",
        "crypto",
        CHART + "BTC-USD?range=5d&interval=1d",
    ),
    Source(
        "yahoo_rss",
        "雅虎财经新闻",
        "Yahoo RSS",
        "US",
        "news",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NVDA&region=US&lang=en-US",
    ),
    Source(
        "sec_edgar",
        "美国 SEC 公告",
        "SEC EDGAR",
        "US",
        "filing",
        "https://data.sec.gov/submissions/CIK0001045810.json",
    ),
    Source(
        "sec_press",
        "美国 SEC 新闻稿",
        "SEC Press Releases",
        "US",
        "regulatory",
        "https://www.sec.gov/news/pressreleases.rss",
    ),
    Source(
        "fred_macro",
        "FRED 宏观指标",
        "FRED Macro",
        "MACRO",
        "macro",
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL",
    ),
    Source(
        "hkex_news",
        "港交所披露易",
        "HKEXnews",
        "HK",
        "filing",
        "https://www1.hkexnews.hk/ncms/json/eds/lcisehk1relsdc_1.json",
    ),
    Source(
        "hkma_press",
        "香港金管局新闻稿",
        "HKMA Press Releases",
        "HK",
        "regulatory",
        "https://api.hkma.gov.hk/public/press-releases?lang=tc&pagesize=5",
    ),
    Source(
        "sfc_press",
        "香港证监会新闻稿",
        "SFC Press Releases",
        "HK",
        "regulatory",
        "https://apps.sfc.hk/edistributionWeb/gateway/TC/news-and-announcements/news/",
    ),
    Source(
        "eastmoney_7x24",
        "东方财富快讯（非官方）",
        "Eastmoney (unofficial)",
        "CN",
        "news",
        "https://np-anotice-stock.eastmoney.com/api/security/ann?page_size=1&page_index=1&ann_type=A",
    ),
)
Row = dict[str, Any]


def valid_body(source: Source, response: httpx.Response) -> bool:
    key = source.source_id
    if not response.content.strip():
        return False
    if key in ("sec_press", "yahoo_rss"):
        return ElementTree.fromstring(response.content).tag.split("}")[-1] in (
            "rss",
            "feed",
            "RDF",
        )
    if key == "fred_macro":
        lines = response.text.splitlines()
        return len(lines) > 1 and "CPIAUCSL" in lines[0] and "," in lines[1]
    if source.url == HKEX_SEARCH or key == "sfc_press":
        body = response.text.lower()
        return (
            "<html" in body
            and ("hkex" if key == "hkex_news" else "sfc") in body
            and "access denied" not in body
        )
    data = response.json()
    if key == "hkex_news":
        return isinstance(data, (list, dict)) and bool(data) and "error" not in data
    if not isinstance(data, dict):
        return False
    if key in ("yahoo_chart", "yahoo_crypto"):
        return bool((data.get("chart") or {}).get("result"))
    if key == "sec_edgar":
        return bool(data.get("filings"))
    if key == "hkma_press":
        return bool((data.get("result") or {}).get("records"))
    return bool((data.get("data") or {}).get("list"))


async def probe(source: Source, client: httpx.AsyncClient, timeout: float) -> Row:
    start = time.monotonic()
    agent = "FinGent Monitor/1.0 (+https://github.com/Mr-coldskin7/FinGent)"
    if source.source_id.startswith("sec_"):
        agent = os.getenv("SEC_USER_AGENT") or "FinGent Monitor support@fingent.org"

    async def get(url: str):
        return await client.get(
            url, headers={"User-Agent": agent}, timeout=timeout, follow_redirects=False
        )

    code = None
    status = "down"
    try:
        async with asyncio.timeout(timeout):
            response = await get(source.url)
            if source.source_id == "hkex_news" and response.status_code == 404:
                source = source._replace(url=HKEX_SEARCH)
                response = await get(source.url)
            code = response.status_code
            note = f"HTTP {code}"
            if 300 <= code < 400 or code == 429:
                status = "degraded"
            elif code == 200:
                if valid_body(source, response):
                    status = "ok"
                else:
                    note = "HTTP 200, invalid body"
    except (TimeoutError, httpx.TimeoutException):
        note = "Timeout"
    except (httpx.HTTPError, OSError):
        note = "Connection failed"
    except (ValueError, AttributeError, ElementTree.ParseError):
        note = "Invalid response"
    latency = round((time.monotonic() - start) * 1000)
    if status == "ok" and latency > 5000:
        status = "degraded"
        note += " (>5s)"
    return dict(
        source._asdict(),
        status=status,
        http_status=code,
        latency_ms=latency,
        checked_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(
            timespec="seconds"
        ),
        note=note,
    )


async def probe_sources(
    client: httpx.AsyncClient | None = None, timeout: float = 10
) -> list[Row]:
    if client is None:
        async with httpx.AsyncClient() as session:
            return await probe_sources(session, timeout)
    return list(await asyncio.gather(*(probe(s, client, timeout) for s in SOURCES)))


def markdown(rows: list[Row]) -> str:
    lines = [
        "| Source | Region | Status | HTTP | ms | Checked | Note |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['source_id']} | {r['region']} | {r['status']} | {r['http_status'] or '—'} | {r['latency_ms']} | {r['checked_at']} | {r['note']} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", nargs="?", const="-", metavar="FILE")
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args()
    rows = asyncio.run(probe_sources(timeout=args.timeout))
    data = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
    if args.markdown == "-":
        print(markdown(rows), end="")
    elif args.markdown:
        Path(args.markdown).write_text(markdown(rows), encoding="utf-8")
    elif not args.output:
        print(data, end="")


if __name__ == "__main__":
    main()
