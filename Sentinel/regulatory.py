"""披露易主板/GEM 公告、金管局新闻稿、香港证监会和美国 SEC 新闻稿。

按北京时间自然日筛选，不做关键词筛选。官方最新列表不是历史档案。
金管局只返回发布日期，因此该源不纳入分钟级发布时延评测。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo

import httpx

from Data.hk_symbols import resolve_hk
from Sentinel.schemas import Event

HK = ZoneInfo("Asia/Hong_Kong")
HKEX = "https://www1.hkexnews.hk/ncms/json/eds/lci{board}1relsdc_{page}.json"
PRESS = {
    "hkma": "https://api.hkma.gov.hk/public/press-releases?lang=sc",
    "sfc": "https://www.sfc.hk/TC/RSS-Feeds/Press-releases",
    "sec_press": "https://www.sec.gov/news/pressreleases.rss",
}
NAMES = {
    "hkex": "披露易",
    "hkma": "香港金融管理局",
    "sfc": "香港证监会",
    "sec_press": "美国 SEC",
}
UNFILTERED_HKEX_LIMIT = 20
MAX_PAGES = 10
RegulatoryFetcher = Callable[[str], Awaitable[str]]


async def _fetch(url: str) -> str:
    agent = "FinGent-Sentinel/1.0 (+https://github.com/Mr-coldskin7/FinGent)"
    if url == PRESS["sec_press"]:
        agent = os.getenv("SEC_USER_AGENT") or agent
    async with httpx.AsyncClient(timeout=12, headers={"User-Agent": agent}) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.content.decode("utf-8-sig")


def _records(source: str, content: str) -> tuple[list[dict], int]:
    if source == "hkex":
        payload = json.loads(content)
        rows = payload["newsInfoLst"]
        pages = int(payload.get("maxNumOfFile", 1))
    elif source == "hkma":
        payload = json.loads(content)
        if payload["header"]["success"] is not True:
            raise ValueError("HKMA upstream error")
        rows, pages = payload["result"]["records"], 1
    else:
        root = ET.fromstring(content)
        if root.tag != "rss" or root.find("channel") is None:
            raise ValueError("Expected RSS")
        rows = [
            {child.tag: child.text for child in node}
            for node in root.findall("./channel/item")
        ]
        pages = 1
    if not isinstance(rows, list):
        raise ValueError("Expected records")
    return rows, pages


def _event(
    source: str,
    row: dict,
    watched: dict[str, str] | None,
    day: date,
    detected: datetime,
) -> Event | None:
    symbols = []
    description = ""
    if source == "hkex":
        published = datetime.strptime(row["relTime"], "%d/%m/%Y %H:%M").replace(
            tzinfo=HK
        )
        issuers = []
        for stock in row["stock"]:
            symbol = resolve_hk(stock["sc"])
            if symbol and (watched is None or symbol in watched):
                symbols.append(symbol if watched is None else watched[symbol])
                if stock.get("sn"):
                    issuers.append(stock["sn"])
        if not symbols:
            return None
        if not row["webPath"]:
            raise ValueError("Missing disclosure link")
        url = urljoin("https://www1.hkexnews.hk/", row["webPath"])
        category = row.get("lTxt") or row.get("sTxt") or ""
        description = " ".join([*issuers, category]).strip()
        precision = "minute"
    elif source == "hkma":
        published = datetime.strptime(row["date"], "%Y-%m-%d").replace(tzinfo=HK)
        url, precision = row["link"], "day"
    else:
        published = parsedate_to_datetime(row["pubDate"])
        if published.tzinfo is None:
            raise ValueError("Missing RSS time zone")
        published = published.astimezone(HK)
        url, precision = row["link"], "second"
        description = row.get("description") or ""
    if published.date() != day or published > detected:
        return None
    title = " ".join(row["title"].split())
    if not title or urlsplit(url).scheme != "https" or not urlsplit(url).hostname:
        raise ValueError("Invalid publication")
    identity = str(row.get("newsId") or row.get("guid") or url)
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return Event(
        event_id=f"evt_{day:%Y%m%d}_{source}_{digest}",
        event_type="filing_event" if source == "hkex" else "news_event",
        symbol=symbols[0] if len(symbols) == 1 else None,
        related_symbols=symbols,
        title=title,
        summary=description.strip() or title,
        source_name=NAMES[source],
        source_url=url,
        occurred_at=(
            day.isoformat()
            if precision == "day"
            else published.isoformat(timespec="seconds")
        ),
        detected_at=detected.isoformat(timespec="seconds"),
        raw_data={
            "source_id": source,
            "article_id": identity,
            "region": "US" if source == "sec_press" else "HK",
            "time_precision": precision,
            "latency_eligible": precision != "day",
            "trading_day": day.isoformat(),
            "headline": title,
        },
    )


async def fetch_regulatory_events(
    *,
    target_day: date,
    failed_sources: list[dict],
    detected_at: str | None = None,
    symbols: list[str] | None = None,
    fetcher: RegulatoryFetcher | None = None,
) -> list[Event]:
    """指定组合时按上市代码分页匹配，未指定时仅取两个板块最新 20 条披露。

    实时按每个响应的到达时刻记录发现时间。测试可注入固定时刻和异步 fetcher。
    """
    fetch = fetcher or _fetch
    watched = (
        None
        if symbols is None
        else {code: s.strip().upper() for s in symbols if (code := resolve_hk(s))}
    )
    cutoff = datetime.fromisoformat(detected_at) if detected_at else None
    if cutoff and cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=HK)

    async def read(source: str, board: str = "") -> list[Event]:
        events = []
        invalid = 0
        error = ""
        try:
            for page in range(1, MAX_PAGES + 1):
                url = HKEX.format(board=board, page=page) if board else PRESS[source]
                body = await fetch(url)
                detected = cutoff or datetime.now(HK)
                rows, pages = _records(source, body)
                for row in rows:
                    try:
                        item = _event(source, row, watched, target_day, detected)
                        if item:
                            events.append(item)
                    except (
                        ValueError,
                        AttributeError,
                        KeyError,
                        TypeError,
                        OverflowError,
                    ):
                        invalid += 1
                if page >= pages or watched is None:
                    break
            else:
                error = "incomplete_pages"
        except httpx.HTTPStatusError as exc:
            error = f"http_{exc.response.status_code}"
        except (httpx.TimeoutException, TimeoutError):
            error = "timeout"
        except (KeyError, TypeError, ValueError, AttributeError, ET.ParseError):
            error = "invalid_response"
        except Exception:
            error = "fetch_failed"
        if invalid or error:
            failed_sources.append(
                {
                    "source_id": source,
                    "status": "partial" if events else "failed",
                    "error": error or f"invalid_records:{invalid}",
                    **({"board": board} if board else {}),
                }
            )
        return events

    jobs = [read(source) for source in PRESS]
    if watched is None or watched:
        jobs.extend(read("hkex", board) for board in ("sehk", "gem"))
    batches = await asyncio.gather(*jobs)
    unique: dict[str, Event] = {}
    for batch in batches:
        for event in batch:
            unique.setdefault(event.event_id, event)
    latest = sorted(
        unique.values(),
        key=lambda e: (e.occurred_at, e.raw_data["article_id"]),
        reverse=True,
    )
    if watched is not None:
        return latest
    # 不影响官方新闻稿数量，单独限制未指定持仓时的披露易流量。
    disclosure_ids = [e.event_id for e in latest if e.event_type == "filing_event"]
    keep = set(disclosure_ids[:UNFILTERED_HKEX_LIMIT])
    return [e for e in latest if e.event_type != "filing_event" or e.event_id in keep]
