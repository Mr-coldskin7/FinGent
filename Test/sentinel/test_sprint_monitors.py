"""冲刺模块单元测试：SEC 8-K 公告、CPI/非农/FOMC 宏观日历、新闻风险监察与多源联合巡检。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from Sentinel.macro_calendar import detect_macro_events
from Sentinel.news_monitor import (
    fetch_news_events,
    load_news_events_from_file,
    match_risk_keywords,
    parse_rss_xml,
)
from Sentinel.runner import run_sentinel_cycle
from Sentinel.sec_8k import (
    fetch_8k_events,
    load_8k_events_from_file,
    load_cik_map,
    parse_submissions_8k,
)
from Sentinel.store import SentinelStore


# ───────────────────────── SEC 8-K 测试 ─────────────────────────
def test_sec_8k_cik_map_and_no_lookahead():
    ciks = load_cik_map()
    assert ciks["NVDA"] == "0001045810"
    assert ciks["TSM"] == "0001046179"
    assert all(len(v) == 10 and v.isdigit() for v in ciks.values())

    sample_submissions: dict[str, Any] = {
        "filings": {
            "recent": {
                "form": ["8-K", "10-Q", "8-K", "6-K"],
                "filingDate": [
                    "2024-04-12",  # 未来日期，必须被无前视过滤掉！
                    "2024-04-10",  # 非 8-K/6-K，跳过
                    "2024-04-09",  # 窗口内 8-K
                    "2024-03-01",  # 超出 7 日回溯窗口，跳过
                ],
                "reportDate": ["2024-04-12", "2024-04-10", "2024-04-08", "2024-03-01"],
                "accessionNumber": [
                    "0001045810-24-000099",
                    "0001045810-24-000088",
                    "0001045810-24-000077",
                    "0001045810-24-000011",
                ],
                "primaryDocument": ["fut.htm", "q.htm", "nvda8k.htm", "old.htm"],
                "items": [["2.02"], [], ["2.02", "5.02"], ["8.01"]],
                "primaryDocDescription": ["8-K", "10-Q", "8-K Earnings", "6-K"],
            }
        }
    }
    filings = parse_submissions_8k(
        "NVDA",
        "0001045810",
        sample_submissions,
        target_day=date(2024, 4, 10),
        lookback_days=7,
    )
    assert len(filings) == 1
    assert filings[0].filing_date == "2024-04-09"
    assert filings[0].items == ["2.02", "5.02"]
    assert "sec.gov/Archives/edgar/data/1045810/" in filings[0].source_url


@pytest.mark.asyncio
async def test_fetch_8k_events_handles_partial_failure(tmp_path: Path):
    async def fake_fetcher(cik: str) -> dict[str, Any] | None:
        if cik == "0001045810":
            return {
                "filings": {
                    "recent": {
                        "form": ["8-K"],
                        "filingDate": ["2024-04-10"],
                        "reportDate": ["2024-04-10"],
                        "accessionNumber": ["0001045810-24-000055"],
                        "primaryDocument": ["doc.htm"],
                        "items": [["4.02"]],
                        "primaryDocDescription": ["Restatement"],
                    }
                }
            }
        return None

    events, failed = await fetch_8k_events(
        ["NVDA", "TSM"],
        target_day=date(2024, 4, 10),
        fetcher=fake_fetcher,
    )
    assert len(events) == 1
    assert events[0].event_type == "filing_event"
    assert events[0].raw_data["high_materiality"] is True
    assert failed == ["TSM"]

    # 离线 JSON 文件加载校验
    pack = tmp_path / "filings.json"
    pack.write_text(
        json.dumps(
            {
                "filings": [
                    {
                        "symbol": "TSM",
                        "filing_date": "2024-04-10",
                        "form": "6-K",
                        "items": ["7.01"],
                        "accession_number": "0001046179-24-000012",
                        "primary_document": "tsm6k.htm",
                    },
                    {
                        "symbol": "TSM",
                        "filing_date": "2024-04-15",  # 未来日期应过滤
                        "form": "6-K",
                        "items": ["7.01"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    offline = load_8k_events_from_file(pack, target_day=date(2024, 4, 10))
    assert len(offline) == 1
    assert offline[0].symbol == "TSM"


# ───────────────────────── 宏观日历测试 ─────────────────────────
@pytest.mark.asyncio
async def test_macro_calendar_cpi_night_and_no_future_leak():
    # 2024-04-10：CPI 已公布，输出 actual=3.5 与 surprise=+0.1
    events = await detect_macro_events(
        target_day=date(2024, 4, 10), lookback_days=0, include_upcoming=False
    )
    assert len(events) == 1
    ev = events[0]
    assert ev.event_id == "evt_20240410_US_CPI"
    assert ev.event_type == "macro_event"
    assert ev.raw_data["phase"] == "released"
    assert ev.raw_data["actual"] == 3.5
    assert ev.raw_data["surprise"] == 0.1
    assert ev.raw_data["macro_node_id"] == "US_CPI"

    # 2024-04-09（前一天）：只能看到 upcoming 提醒，绝不能泄露第二天的 actual/surprise！
    pre_events = await detect_macro_events(
        target_day=date(2024, 4, 9),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
    )
    assert len(pre_events) == 1
    assert pre_events[0].raw_data["phase"] == "upcoming"
    assert pre_events[0].raw_data["actual"] is None
    assert pre_events[0].raw_data["surprise"] is None


@pytest.mark.asyncio
async def test_macro_calendar_fred_enrichment():
    async def fake_fred(series_id: str) -> float | None:
        return 3.1 if series_id == "CPIAUCSL" else None

    events = await detect_macro_events(
        target_day=date(2027, 1, 13),
        lookback_days=0,
        include_upcoming=False,
        fred_fetcher=fake_fred,
    )
    assert len(events) == 1
    assert events[0].raw_data["actual"] == 3.1


# ───────────────────────── 新闻监察测试 ─────────────────────────
@pytest.mark.asyncio
async def test_news_monitor_filters_noise_and_enforces_no_lookahead(tmp_path: Path):
    hits, sev = match_risk_keywords("US announces new export control on AI chips")
    assert sev == "HIGH" and "export control" in hits
    assert match_risk_keywords("Company launches new gaming mouse")[1] == "NONE"

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>NVDA faces new export control restrictions on high-end GPUs</title>
        <link>https://example.com/news/1</link>
        <description>Regulators weigh tighter export ban affecting data center shipments.</description>
        <pubDate>Wed, 10 Apr 2024 12:30:00 GMT</pubDate>
      </item>
      <item>
        <title>NVDA unveils new gaming wallpaper pack</title>
        <link>https://example.com/news/2</link>
        <description>Cosmetic update for gamers.</description>
        <pubDate>Wed, 10 Apr 2024 12:30:00 GMT</pubDate>
      </item>
      <item>
        <title>Future guidance cut leaked</title>
        <link>https://example.com/news/3</link>
        <description>Future news must not appear.</description>
        <pubDate>Fri, 12 Apr 2024 12:30:00 GMT</pubDate>
      </item>
    </channel></rss>
    """
    parsed = parse_rss_xml("NVDA", rss_xml, target_day=date(2024, 4, 10))
    assert len(parsed) == 2  # 第 3 条未来新闻已过滤

    async def fake_rss(sym: str) -> str | None:
        return rss_xml if sym == "NVDA" else None

    events, failed = await fetch_news_events(
        ["NVDA", "MSFT"], target_day=date(2024, 4, 10), fetcher=fake_rss
    )
    assert len(events) == 1  # 仅保留命中风控关键词的第 1 条
    assert events[0].event_type == "news_event"
    assert events[0].raw_data["news_severity"] == "HIGH"
    assert failed == ["MSFT"]

    # 离线 JSON 包测试
    news_pack = tmp_path / "news.json"
    news_pack.write_text(
        json.dumps(
            {
                "news": [
                    {
                        "symbol": "TSM",
                        "title": "TSMC reports brief fab supply disruption after quake",
                        "published_at": "2024-04-10T10:00:00+08:00",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    off_events = load_news_events_from_file(news_pack, target_day=date(2024, 4, 10))
    assert len(off_events) == 1
    assert off_events[0].symbol == "TSM"


# ───────────────────────── 多源整合端到端巡检 ─────────────────────────
@pytest.mark.asyncio
async def test_multi_source_sentinel_cycle_combines_all_four_sources(tmp_path: Path):
    days: list[date] = []
    cur = date(2024, 3, 5)
    while len(days) < 26:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    # 强行把最后一天对齐到 2024-04-10（CPI 之夜）
    days[-1] = date(2024, 4, 10)
    closes = [100.0 + (i % 2) * 0.4 for i in range(25)] + [95.0]
    vols = [1_000_000.0] * 25 + [2_500_000.0]

    data_dir = tmp_path / "bars"
    data_dir.mkdir()
    pd.DataFrame(
        {
            "date": [d.isoformat() for d in days],
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": vols,
        }
    ).to_csv(data_dir / "NVDA.csv", index=False)

    f8k = tmp_path / "8k.json"
    f8k.write_text(
        json.dumps(
            [
                {
                    "symbol": "TSM",
                    "filing_date": "2024-04-10",
                    "form": "6-K",
                    "items": ["2.02"],
                    "accession_number": "0001046179-24-000088",
                    "primary_document": "tsm.htm",
                }
            ]
        ),
        encoding="utf-8",
    )
    news = tmp_path / "news.json"
    news.write_text(
        json.dumps(
            [
                {
                    "symbol": "NVDA",
                    "title": "Analysts warn of semiconductor export control risk",
                    "published_at": "2024-04-10T20:33:00+08:00",
                }
            ]
        ),
        encoding="utf-8",
    )

    store = SentinelStore(tmp_path / "multi.db")
    replay_path = tmp_path / "multi_replay.json"
    report = await run_sentinel_cycle(
        data_dir=data_dir,
        target_day=date(2024, 4, 10),
        enable_macro=True,
        filings_8k_file=f8k,
        news_file=news,
        store=store,
        dry_run_push=True,
        export_replay_path=replay_path,
    )
    # 4 种事件源全部命中并落库：行情异动 + CPI 宏观 + 6-K 公告 + 风险新闻
    assert report.detected_events == 4
    assert report.new_alerts == 4
    assert replay_path.is_file()
    types_in_db = {e.event_type for e in store.list_events()}
    assert types_in_db == {
        "price_volume_anomaly",
        "macro_event",
        "filing_event",
        "news_event",
    }
