"""新闻与舆情风险监察（冲刺项：Yahoo Finance RSS 免费源 + 离线历史包 + 风险关键词过滤）。

设计要点：
- 默认直连 Yahoo Finance RSS（免 Key、解析稳定），并支持读取 4 号离线新闻 JSON 包；
- 内置中英文金融风控关键词过滤（指引下修、出口管制、监管调查、供应链中断、业绩爆雷等），
  只把真正具备风险信号的重大新闻转为 Event(event_type="news_event")，降低日常误报率；
- 严格无前视：仅采集 published_date <= target_day 的新闻。
"""

from __future__ import annotations

import asyncio
import email.utils
import hashlib
import json
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Awaitable, Callable, Optional
from zoneinfo import ZoneInfo

import httpx

from Sentinel.schemas import Event

SHANGHAI = ZoneInfo("Asia/Shanghai")
logger = logging.getLogger(__name__)

# 高危/中危风险关键词（中英文，用于从海量资讯中筛出需要风控介入的新闻）
HIGH_RISK_KEYWORDS: tuple[str, ...] = (
    "export control",
    "export ban",
    "sanction",
    "antitrust",
    "sec investigation",
    "doj probe",
    "guidance cut",
    "cuts guidance",
    "lowers outlook",
    "profit warning",
    "restatement",
    "recall",
    "default",
    "bankruptcy",
    "supply disruption",
    "production halt",
    "出口管制",
    "制裁",
    "反垄断",
    "立案调查",
    "业绩下修",
    "业绩预警",
    "指引下调",
    "停产",
    "供应链中断",
    "违约",
    "财务造假",
)

MEDIUM_RISK_KEYWORDS: tuple[str, ...] = (
    "downgrade",
    "lawsuit",
    "tariff",
    "layoff",
    "executive departure",
    "cfo resign",
    "ceo resign",
    "delay",
    "shortage",
    "miss estimates",
    "missed expectations",
    "plunge",
    "slump",
    "下调评级",
    "诉讼",
    "关税",
    "裁员",
    "高管离职",
    "延期",
    "短缺",
    "不及预期",
    "大幅回调",
)

RssFetcher = Callable[[str], Awaitable[Optional[str]]]


@dataclass(frozen=True)
class NewsItem:
    symbol: str
    title: str
    summary: str
    url: str
    published_at: str
    source_name: str = "Yahoo Finance RSS"


_HALT = r"停产|停產|供应链中断|供應鏈中斷|production halt(?:ed)?|supply disruption"
_DENIAL = re.compile(
    rf"(?<!未)(?:没有|并未|並未|并无|未曾|否认|否認|不存在|无|未)(?:发生|出现)?(?:{_HALT})"
    rf"|(?:{_HALT})(?:的)?(?:传闻|消息|报道|传言|说法)?(?:并不属实|不属实|不实|系谣言|为谣言)"
    rf"|\b(?:denies|denied|no)\s+(?:reports? of\s+)?(?:a\s+)?(?:{_HALT})\b",
    re.I,
)
_RESTART = re.compile(
    r"(?:已经|已|全面|正式|逐步)复产|(?:已|全面|正式)恢复生产|供应(?:链)?已恢复"
    r"|\b(?:production (?:has )?resumed|resumes? production)\b",
    re.I,
)
_HALT_WORDS = re.compile(_HALT, re.I)
_CLARIFY = re.compile(rf"澄清(?:有关|关于)?(?:{_HALT})(?:传闻|传言|消息|谣言)", re.I)


def production_signal(text: str) -> str:
    """Classify what the report says, never infer that an incident is resolved."""
    remaining, denied = _DENIAL.subn(" ", text)
    remaining, clarified = _CLARIFY.subn(" ", remaining)
    if _HALT_WORDS.search(remaining):
        return "disruption"
    if denied:
        return "denial"
    if clarified:
        return "clarification"
    if _RESTART.search(text):
        return "restart"
    return ""


def match_risk_keywords(text: str) -> tuple[list[str], str]:
    """Scope denials to their own claim. Keep independent risk words in the same story."""
    lowered = (text or "").lower()
    remaining, denied = _DENIAL.subn(" ", lowered)
    remaining, clarified = _CLARIFY.subn(" ", remaining)
    high_hits = [kw for kw in HIGH_RISK_KEYWORDS if kw in remaining]
    if "停產" in remaining or "供應鏈中斷" in remaining:
        high_hits.append("供应异常")
    med_hits = [kw for kw in MEDIUM_RISK_KEYWORDS if kw in lowered]
    if denied:
        med_hits.append("停产或断供澄清")
    if clarified:
        med_hits.append("待核实的澄清")
    if _RESTART.search(lowered):
        med_hits.append("复产或恢复供应")
    if high_hits:
        return [*high_hits, *med_hits], "HIGH"
    if med_hits:
        return med_hits, "MEDIUM"
    return [], "NONE"


def _parse_pubdate(raw_date: str | None) -> tuple[date, str]:
    if not raw_date:
        raise ValueError("missing publication date")
    raw = raw_date.strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=SHANGHAI)
        bj = dt.astimezone(SHANGHAI)
        return bj.date(), bj.isoformat(timespec="seconds")
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=SHANGHAI)
        bj = dt.astimezone(SHANGHAI)
        return bj.date(), bj.isoformat(timespec="seconds")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid publication date") from exc


def parse_rss_xml(
    symbol: str,
    xml_text: str,
    *,
    target_day: date | None = None,
    lookback_days: int = 3,
    strict: bool = False,
    invalid: list[str] | None = None,
) -> list[NewsItem]:
    """解析 Yahoo Finance RSS XML 并按窗口做无前视时间过滤。"""
    end_day = target_day or datetime.now(SHANGHAI).date()
    start_day = end_day - timedelta(days=max(0, lookback_days))
    sym = symbol.strip().upper()

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        if strict:
            raise
        return []
    if strict and root.tag not in ("rss", "channel") and not root.findall(".//item"):
        raise ValueError("unexpected RSS document")

    items: list[NewsItem] = []
    for node in root.findall(".//item"):
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        desc = (node.findtext("description") or "").strip()
        pub_raw = node.findtext("pubDate")
        try:
            if not title or (strict and len((pub_raw or "").strip()) <= 10):
                raise ValueError("incomplete RSS item")
            pub_day, pub_iso = _parse_pubdate(pub_raw)
        except ValueError:
            if invalid is not None:
                invalid.append(sym)
            if strict or not title:
                continue
            # Browsing still shows undated headlines, separate from measured alerts.
            pub_day, pub_iso = end_day, end_day.isoformat()
        if pub_day > end_day or pub_day < start_day:
            continue
        items.append(
            NewsItem(
                symbol=sym,
                title=title,
                summary=desc or title,
                url=link or f"https://finance.yahoo.com/quote/{sym}/news/",
                published_at=pub_iso,
            )
        )
    return items


def news_item_to_event(
    item: NewsItem,
    *,
    detected_at: str | None = None,
    include_unmatched: bool = False,
) -> Event | None:
    """默认筛选风险关键词；模型判断模式下传递原始候选，避免关键词漏报。"""
    hits, severity = match_risk_keywords(f"{item.title} {item.summary}")
    if severity == "NONE" and not include_unmatched:
        return None

    pub_day = item.published_at[:10]
    digest = hashlib.sha256(
        f"{item.symbol}|{pub_day}|{item.title}".encode("utf-8")
    ).hexdigest()[:8]
    event_id = f"evt_{pub_day.replace('-', '')}_{item.symbol}_news_{digest}"
    det_ts = detected_at or datetime.now(SHANGHAI).isoformat(timespec="seconds")

    return Event(
        event_id=event_id,
        event_type="news_event",
        symbol=item.symbol,
        related_symbols=[item.symbol],
        title=item.title,
        summary=item.summary[:1200],
        occurred_at=item.published_at,
        detected_at=det_ts,
        source_name=item.source_name,
        source_url=item.url,
        raw_data={
            "trading_day": pub_day,
            "matched_keywords": hits,
            "news_severity": severity,
            "headline": item.title,
            "triggers": [f"news_{severity.lower()}"] if hits else [],
        },
    )


async def default_yahoo_rss_fetcher(symbol: str) -> str | None:
    """拉取 Yahoo Finance 个股新闻 RSS（免 API Key）。"""
    url = (
        f"https://feeds.finance.yahoo.com/rss/2.0/headline"
        f"?s={symbol.strip().upper()}&region=US&lang=en-US"
    )
    try:
        async with httpx.AsyncClient(
            timeout=10.0,
            headers={"User-Agent": "Mozilla/5.0 FinGent-Sentinel/1.0"},
        ) as client:
            resp = await client.get(url)
        if resp.status_code != 200:
            return None
        return resp.text
    except Exception:
        return None


def load_news_events_from_file(
    path: Path,
    *,
    symbols: list[str] | None = None,
    target_day: date | None = None,
    lookback_days: int = 3,
    include_unmatched: bool = False,
) -> list[Event]:
    """从本地离线 JSON 加载历史新闻包并执行风控关键词筛选。"""
    if not path.is_file():
        raise FileNotFoundError(f"离线新闻包不存在: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = raw.get("news") if isinstance(raw, dict) else raw
    if not isinstance(records, list):
        raise ValueError(f"离线新闻文件格式错误: {path}")

    wanted = {s.strip().upper() for s in symbols} if symbols else None
    end_day = target_day
    start_day = (
        end_day - timedelta(days=max(0, lookback_days)) if end_day is not None else None
    )

    events: list[Event] = []
    for row in records:
        sym = str(row.get("symbol", "")).strip().upper()
        if not sym or (wanted is not None and sym not in wanted):
            continue
        pub_raw = str(row.get("published_at") or row.get("date") or "")
        try:
            pub_day, pub_iso = _parse_pubdate(pub_raw)
        except ValueError:
            # Without a date it cannot be placed in time; keep the rest of the pack.
            logger.warning("Skipped a news record without a usable date: %s", sym)
            continue
        if end_day is not None and pub_day > end_day:
            continue
        if start_day is not None and pub_day < start_day:
            continue
        item = NewsItem(
            symbol=sym,
            title=str(row.get("title", "")),
            summary=str(row.get("summary") or row.get("title") or ""),
            url=str(row.get("url") or f"https://finance.yahoo.com/quote/{sym}/news/"),
            published_at=pub_iso,
            source_name=str(row.get("source_name") or "News (Offline Pack)"),
        )
        ev = news_item_to_event(
            item,
            detected_at=row.get("detected_at") or pub_iso,
            include_unmatched=include_unmatched,
        )
        if ev is not None:
            if not row.get("detected_at") or len(pub_raw) <= 10:
                ev.raw_data["latency_eligible"] = False
            events.append(ev)
    return events


async def fetch_news_events(
    symbols: list[str],
    *,
    target_day: date | None = None,
    lookback_days: int = 3,
    max_per_symbol: int = 2,
    include_unmatched: bool = False,
    fetcher: RssFetcher = default_yahoo_rss_fetcher,
    detected_at: str | None = None,
) -> tuple[list[Event], list[str]]:
    """并发拉取多只标的 RSS 新闻并筛出风险事件；单标按严重度去噪限流，避免告警刷屏。"""
    sem = asyncio.Semaphore(4)
    events: list[Event] = []
    failed: list[str] = []

    async def _one(sym: str) -> None:
        s = sym.strip().upper()
        try:
            async with sem:
                xml_text = await fetcher(s)
            if not xml_text:
                raise ValueError("Empty response")
            observed = (
                datetime.fromisoformat(detected_at)
                if detected_at
                else datetime.now(SHANGHAI)
            )
            if observed.tzinfo is None:
                observed = observed.replace(tzinfo=SHANGHAI)
            invalid: list[str] = []
            items = parse_rss_xml(
                s,
                xml_text,
                target_day=target_day,
                lookback_days=lookback_days,
                strict=True,
                invalid=invalid,
            )
            if invalid:
                failed.append(s)
        except Exception:
            failed.append(s)
            return
        sym_events: list[Event] = []
        for item in items:
            if datetime.fromisoformat(item.published_at) > observed:
                continue
            ev = news_item_to_event(
                item,
                detected_at=observed.isoformat(timespec="seconds"),
                include_unmatched=include_unmatched,
            )
            if ev is not None:
                sym_events.append(ev)
        # 按时间倒序 + 风险等级（HIGH 优先）保留前 max_per_symbol 条，防同股转载刷屏
        sym_events.sort(key=lambda e: e.occurred_at, reverse=True)
        if not include_unmatched:
            sym_events.sort(
                key=lambda e: 0 if e.raw_data.get("news_severity") == "HIGH" else 1
            )
        # Do not let older HIGH stories crowd a later correction out of every poll.
        limit = max(1, max_per_symbol)
        events.extend(sym_events if include_unmatched else sym_events[:limit])
        if not include_unmatched:
            for event in sym_events[limit:]:
                if production_signal(f"{event.title} {event.summary}") in (
                    "denial",
                    "restart",
                    "clarification",
                ):
                    events.append(event)
                    break

    await asyncio.gather(*(_one(s) for s in symbols))
    return events, failed
