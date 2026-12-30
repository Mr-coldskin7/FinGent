"""东方财富 7×24 快讯与持仓公告。仅采集公开数据，相关性留给后续判断。"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import httpx

from Data.hk_symbols import resolve_hk
from Sentinel.markets import is_crypto
from Sentinel.schemas import Event

SHANGHAI = ZoneInfo("Asia/Shanghai")
FAST = "https://np-weblist.eastmoney.com/comm/web/getFastNewsList"
ANN = "https://np-anotice-stock.eastmoney.com/api/security/ann"
Fetcher = Callable[[str], Awaitable[str]]


async def _fetch(url: str) -> str:
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.text


def _watchlist(symbols: list[str]) -> dict[str, dict[str, str]]:
    """用东财代码查公告，但事件保留组合原始标的，供持仓穿透。"""
    watched: dict[str, dict[str, str]] = {"CN": {}, "HK": {}, "US": {}}
    for raw in symbols:
        symbol = raw.strip().upper()
        if is_crypto(symbol):
            continue
        hk = resolve_hk(symbol)
        if hk and hk.removesuffix(".HK").isdigit():
            watched["HK"][hk.removesuffix(".HK").zfill(5)] = symbol
        elif match := re.fullmatch(
            r"(?:SH|SZ|BJ)?([0-9]{6})(?:\.(?:SS|SZ|SH|BJ))?", symbol
        ):
            watched["CN"][match[1]] = symbol
        else:
            watched["US"][symbol] = symbol
    return watched


def _published(text: str) -> datetime:
    # display_time 形如 2026-12-11 17:05:02:230。notice_date 常是次日零时。
    if len(text) < 19:
        raise ValueError("missing release time")
    text = re.sub(r"(?<=\d{2}:\d{2}:\d{2}):(\d{3})$", r".\1", text)
    dt = datetime.fromisoformat(text)
    return dt.astimezone(SHANGHAI) if dt.tzinfo else dt.replace(tzinfo=SHANGHAI)


def _news_symbols(
    row: dict[str, Any], watched: dict[str, dict[str, str]]
) -> tuple[str, list[str]]:
    markets = {"0": "CN", "1": "CN", "116": "HK", "105": "US", "106": "US", "107": "US"}
    matches = {}
    for entry in row.get("stockList") or []:
        market, _, code = entry.partition(".")
        region = markets.get(market)
        if region and (symbol := watched[region].get(code)):
            matches[symbol] = region
    return next(iter(matches.values()), "CN"), list(matches)


def _parse(
    row: dict[str, Any],
    source: str,
    watched: dict[str, dict[str, str]],
    day: date,
    cutoff: datetime,
) -> Event | None:
    news = source == "eastmoney_724"
    article = row["code" if news else "art_code"]
    if not re.fullmatch(r"[A-Za-z0-9]+", article):
        raise ValueError("article id")
    published = _published(row["showTime" if news else "display_time"])
    if published.date() != day or published > cutoff:
        return None
    title = row["title"].strip()
    if not title:
        raise ValueError("missing title")
    if news:
        region, symbols = _news_symbols(row, watched)
        name = "东方财富 7×24"
        url = f"https://finance.eastmoney.com/a/{article}.html"
        summary = (row.get("summary") or title).strip()
    else:
        region = "HK" if source == "eastmoney_hk" else "CN"
        code_map = watched[region]
        codes = [item["stock_code"] for item in row["codes"]]
        if not codes:
            raise ValueError("missing stock codes")
        relevant = [code for code in codes if code in code_map]
        if not relevant:
            return None
        symbols = [code_map[code] for code in relevant]
        name = "东方财富港股公告" if region == "HK" else "东方财富 A 股公告"
        url = f"https://data.eastmoney.com/notices/detail/{relevant[0]}/{article}.html"
        summary = title
    return Event(
        event_id=f"evt_{source}_{article}",
        event_type="news_event" if news else "filing_event",
        symbol=symbols[0] if len(symbols) == 1 else None,
        related_symbols=symbols,
        title=title,
        summary=summary[:1200],
        occurred_at=published.isoformat(timespec="seconds"),
        detected_at=cutoff.isoformat(timespec="seconds"),
        source_name=name,
        source_url=url,
        raw_data={
            "region": region,
            "source_id": source,
            "article_id": article,
            "headline": title,
            "trading_day": day.isoformat(),
            "time_precision": "second",
            "latency_eligible": True,
        },
    )


async def fetch_cn_events(
    *,
    symbols: list[str],
    target_day: date,
    detected_at: str | None = None,
    failed_sources: list[dict],
    fetcher: Fetcher | None = None,
    include_hk: bool = True,
) -> list[Event]:
    """快讯取最近 50 条；公告按持仓批量检索。已启用披露易时可关闭港股镜像。"""
    fetch = fetcher or _fetch
    watched = _watchlist(symbols)
    fixed = datetime.fromisoformat(detected_at) if detected_at else None
    if fixed and fixed.tzinfo is None:
        fixed = fixed.replace(tzinfo=SHANGHAI)
    requests = {
        "eastmoney_724": FAST
        + "?"
        + urlencode(
            {
                "client": "web",
                "biz": "web_724",
                "fastColumn": 102,
                "sortEnd": "",
                "pageSize": 50,
                "req_trace": time.time_ns() // 1_000_000,
            }
        )
    }
    for region, typ in (("CN", "A"), ("HK", "H")):
        if not watched[region] or (region == "HK" and not include_hk):
            continue
        # 接口按公告日期筛选，放宽上界以包含提前展示的公告，逐条再按发布时间过滤。
        requests["eastmoney_" + region.lower()] = (
            ANN
            + "?"
            + urlencode(
                {
                    "sr": -1,
                    "page_size": 100,
                    "ann_type": typ,
                    "client_source": "web",
                    "stock_list": ",".join(sorted(watched[region])),
                    "begin_time": target_day.isoformat(),
                    "end_time": (target_day + timedelta(days=7)).isoformat(),
                }
            )
        )

    async def read(source: str, url: str) -> list[Event]:
        events: list[Event] = []
        news = source == "eastmoney_724"
        invalid = 0
        failure = ""
        try:
            page = 1
            while True:
                text = await fetch(url if news else f"{url}&page_index={page}")
                cutoff = fixed or datetime.now(SHANGHAI)
                payload = json.loads(text)
                if payload.get("code" if news else "success", 1) not in (1, "1"):
                    raise ValueError("upstream error")
                data = payload["data"]
                rows = data["fastNewsList" if news else "list"]
                if not isinstance(rows, list):
                    raise ValueError("bad response")
                for row in rows:
                    try:
                        item = _parse(row, source, watched, target_day, cutoff)
                        if item is not None:
                            events.append(item)
                    except (AttributeError, KeyError, TypeError, ValueError):
                        invalid += 1
                if news or page * 100 >= int(data.get("total_hits", len(rows))):
                    break
                if page >= 10 or not rows:
                    failure = "incomplete_pages"
                    break
                page += 1
        except httpx.HTTPStatusError as exc:
            failure = f"http_{exc.response.status_code}"
        except (httpx.TimeoutException, TimeoutError):
            failure = "timeout"
        except (KeyError, TypeError, AttributeError, ValueError):
            failure = "invalid_response"
        except Exception:
            failure = "fetch_failed"
        if invalid or failure:
            failed_sources.append(
                {
                    "source_id": source,
                    "status": "partial" if events else "failed",
                    "error": failure or f"invalid_records:{invalid}",
                }
            )
        return events

    batches = await asyncio.gather(*(read(k, url) for k, url in requests.items()))
    unique = {ev.event_id: ev for batch in batches for ev in batch}
    return sorted(unique.values(), key=lambda e: (e.occurred_at, e.event_id))
