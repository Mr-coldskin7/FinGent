"""宏观监测仪表盘数据提供层（US / HK / CN 多源实时拉取 + 持仓传导映射）。

数据源策略：每项指标按顺序尝试多个来源（见 macro_sources.py），全部失败时返回空值，
不用写死的数字代替。返回的 source_name 是这次实际用到的来源。
- 美国利率 / CPI / 非农 / 失业率：FRED API（有 FRED_API_KEY 时）→ FRED CSV → 纽约联储或劳工统计局
- 美债收益率：Yahoo → 美国财政部 → FRED CSV
- HIBOR：1M 先用金管局每日数据；3M 金管局每日接口没有，先用东方财富，再用金管局月报
- 中国 LPR：中国货币网 → 东方财富 → AKShare；中国 CPI：东方财富 → OECD → AKShare
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import sqlite3
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx

from Data.providers import macro_sources as sources
from Data.providers import macro_store
from Data.providers.ak_isolated import ak_call
from Data.providers.macro_sources import Feeds, LiveSeries, Point, Source
from Data.providers.yahoo_us import fetch_daily_bars
from Sentinel.macro_calendar import (
    DEFAULT_CALENDAR_PATH,
    is_sane_fred_value,
    load_macro_calendar,
)
from Sentinel.portfolios import DEFAULT_PORTFOLIOS_PATH, load_portfolios
from Sentinel.schemas import Portfolio

Region = Literal["US", "HK", "CN"]

SHANGHAI = ZoneInfo("Asia/Shanghai")
logger = logging.getLogger(__name__)
CACHE_TTL_SECONDS = 300.0
EMPTY_CACHE_TTL_SECONDS = 15.0
# The endpoint is public: a forced refresh must not become an outbound request amplifier.
MIN_REFRESH_SECONDS = 30.0
AK_TIMEOUT = 12.0
# How long a stored series is used before its sources are asked again.
DAILY_TTL_SECONDS = 600.0
MONTHLY_TTL_SECONDS = 3600.0
# With stored numbers at hand, nobody waits longer than this for newer ones.
REFRESH_WAIT_SECONDS = 3.0

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
HKMA_HIBOR_URL = (
    "https://api.hkma.gov.hk/public/market-data-and-statistics/"
    "daily-monetary-statistics/daily-figures-interbank-liquidity?pagesize=60"
)

# ───────────────────────── FOMC 加息/降息周期时间轴 ─────────────────────────
FOMC_RATE_TIMELINE: list[dict[str, Any]] = [
    {
        "date": "2022-03-16",
        "action": "hike",
        "bps": 25,
        "rate_after": 0.50,
        "summary": "疫情后首次加息 25bp，正式开启本轮货币紧缩周期",
    },
    {
        "date": "2022-05-04",
        "action": "hike",
        "bps": 50,
        "rate_after": 1.00,
        "summary": "2000 年以来首次单次加息 50bp，同步公布缩表路线图",
    },
    {
        "date": "2022-06-15",
        "action": "hike",
        "bps": 75,
        "rate_after": 1.75,
        "summary": "应对 8.6% 通胀阶段高位，1994 年以来首次单次加息 75bp",
    },
    {
        "date": "2022-07-27",
        "action": "hike",
        "bps": 75,
        "rate_after": 2.50,
        "summary": "连续第二次加息 75bp，利率升至中性区间附近",
    },
    {
        "date": "2022-09-21",
        "action": "hike",
        "bps": 75,
        "rate_after": 3.25,
        "summary": "连续第三次加息 75bp，点阵图显著上调终端利率预期",
    },
    {
        "date": "2022-11-02",
        "action": "hike",
        "bps": 75,
        "rate_after": 4.00,
        "summary": "连续第四次加息 75bp，联邦基金利率目标上限触及 4.00%",
    },
    {
        "date": "2022-12-14",
        "action": "hike",
        "bps": 50,
        "rate_after": 4.50,
        "summary": "通胀连续回落后放缓单次加息幅度至 50bp",
    },
    {
        "date": "2023-02-01",
        "action": "hike",
        "bps": 25,
        "rate_after": 4.75,
        "summary": "回归常规 25bp 步幅，强调利率需在限制性区间维持更久",
    },
    {
        "date": "2023-03-22",
        "action": "hike",
        "bps": 25,
        "rate_after": 5.00,
        "summary": "区域性银行压力下仍加息 25bp，利率升至 4.75%–5.00%",
    },
    {
        "date": "2023-05-03",
        "action": "hike",
        "bps": 25,
        "rate_after": 5.25,
        "summary": "累计加息 500bp，暗示逐步评估累计紧缩效应",
    },
    {
        "date": "2023-07-26",
        "action": "hike",
        "bps": 25,
        "rate_after": 5.50,
        "summary": "触及本轮周期峰值 5.25%–5.50%，创 22 年新高",
    },
    {
        "date": "2024-05-01",
        "action": "hold",
        "bps": 0,
        "rate_after": 5.50,
        "summary": "一季度通胀黏性超预期，维持高位利率并放缓国债缩表节奏",
    },
    {
        "date": "2024-09-18",
        "action": "cut",
        "bps": -50,
        "rate_after": 5.00,
        "summary": "大幅降息 50bp，正式开启本轮降息周期以呵护就业市场",
    },
    {
        "date": "2024-11-07",
        "action": "cut",
        "bps": -25,
        "rate_after": 4.75,
        "summary": "下调 25bp，步入温和渐进式政策利率正常化路径",
    },
    {
        "date": "2024-12-18",
        "action": "cut",
        "bps": -25,
        "rate_after": 4.50,
        "summary": "年内第三次降息，同时上调通胀预测并放缓 2025 年降息斜率",
    },
    {
        "date": "2025-03-19",
        "action": "hold",
        "bps": 0,
        "rate_after": 4.50,
        "summary": "贸易政策与通胀不确定性升温，维持 4.25%–4.50% 观望",
    },
    {
        "date": "2025-09-17",
        "action": "cut",
        "bps": -25,
        "rate_after": 4.25,
        "summary": "就业降温信号显现，重启 25bp 预防式降息",
    },
    {
        "date": "2025-10-29",
        "action": "cut",
        "bps": -25,
        "rate_after": 4.00,
        "summary": "连续降息 25bp，缓解短端实际利率对经济活动的约束",
    },
    {
        "date": "2025-12-10",
        "action": "cut",
        "bps": -25,
        "rate_after": 3.75,
        "summary": "年末再度降息 25bp 至 3.50%–3.75%，向中性利率区间靠拢",
    },
    {
        "date": "2026-01-28",
        "action": "hold",
        "bps": 0,
        "rate_after": 3.75,
        "summary": "维持 3.50%–3.75% 利率区间不变，等待通胀与就业数据进一步验证",
    },
]

# ───────────────────────── 指标元信息 ─────────────────────────
_INDICATOR_SPECS: list[dict[str, Any]] = [
    {
        "id": "us_rate",
        "name": "美国联邦基金利率目标上限",
        "region": "US",
        "category": "利率",
        "unit": "%",
        "source_name": "Federal Reserve (FRED DFEDTARU)",
        "source_url": "https://fred.stlouisfed.org/series/DFEDTARU",
        "fred_series": "DFEDTARU",
        "fred_units": "lin",
        "impact_summary": (
            "全球无风险利率定价锚。政策利率抬升推高权益贴现率并压制高估值科技与半导体成长倍数；"
            "降息周期则改善流动性与估值弹性。"
        ),
    },
    {
        "id": "us_cpi",
        "name": "美国 CPI 同比",
        "region": "US",
        "category": "通胀",
        "unit": "%",
        "source_name": "U.S. Bureau of Labor Statistics (FRED CPIAUCSL)",
        "source_url": "https://fred.stlouisfed.org/series/CPIAUCSL",
        "fred_series": "CPIAUCSL",
        "bls_series": "CUSR0000SA0",
        "fred_units": "pc1",
        "impact_summary": (
            "直接牵动美联储利率路径与长端美债收益率。CPI 超预期上行往往引发"
            "「CPI 之夜」式高久期科技股杀估值与波动率飙升。"
        ),
    },
    {
        "id": "us_nfp",
        "name": "美国非农新增就业",
        "region": "US",
        "category": "就业",
        "unit": "千人",
        "source_name": "U.S. Bureau of Labor Statistics (FRED PAYEMS)",
        "source_url": "https://fred.stlouisfed.org/series/PAYEMS",
        "fred_series": "PAYEMS",
        "bls_series": "CES0000000001",
        "fred_units": "chg",
        "impact_summary": (
            "衡量美国劳动力市场景气的核心高频指标。新增就业过热推迟降息预期；"
            "骤降则加剧衰退担忧并波及企业 IT 与消费电子资本开支。"
        ),
    },
    {
        "id": "us_unemployment",
        "name": "美国失业率",
        "region": "US",
        "category": "就业",
        "unit": "%",
        "source_name": "U.S. Bureau of Labor Statistics (FRED UNRATE)",
        "source_url": "https://fred.stlouisfed.org/series/UNRATE",
        "fred_series": "UNRATE",
        "bls_series": "LNS14000000",
        "fred_units": "lin",
        "impact_summary": (
            "监测美国经济软着陆与萨姆规则风险的关键指标。温和抬升为宽松留出空间，"
            "快速攀升则触发周期敏感与高贝塔科技板块避险抛售。"
        ),
    },
    {
        "id": "us_10y",
        "name": "美国 10 年期国债收益率",
        "region": "US",
        "category": "利率",
        "unit": "%",
        "source_name": "Yahoo Finance (^TNX)",
        "source_url": "https://finance.yahoo.com/quote/%5ETNX",
        "yahoo_symbol": "^TNX",
        "impact_summary": (
            "权益资产 DCF 估值的核心分母。10Y 收益率急升对 AI 算力、云软件与半导体设备"
            "等长久期成长股估值冲击最为显著。"
        ),
    },
    {
        "id": "us_3m",
        "name": "美国 13 周国债收益率",
        "region": "US",
        "category": "利率",
        "unit": "%",
        "source_name": "Yahoo Finance (^IRX)",
        "source_url": "https://finance.yahoo.com/quote/%5EIRX",
        "yahoo_symbol": "^IRX",
        "impact_summary": (
            "紧贴联邦基金利率预期的短端基准。与 10 年期国债收益率的利差（10Y−3M）"
            "是判断收益率曲线倒挂与衰退周期的核心前瞻信号。"
        ),
    },
    {
        "id": "hk_hibor_1m",
        "name": "香港 1M HIBOR",
        "region": "HK",
        "category": "流动性",
        "unit": "%",
        "source_name": "香港金融管理局 (HKMA Open API)",
        "source_url": "https://apidocs.hkma.gov.hk/documentation/market-data-and-statistics/daily-monetary-statistics/daily-figures-interbank-liquidity/",
        "hkma_key": "hk_hibor_1m",
        "impact_summary": (
            "港元拆息与按揭利率定价核心，在联系汇率制下紧密跟随美元流动性。"
            "1M HIBOR 走高收紧香港银行间资金面，压制港股及亚太科技外资风险偏好。"
        ),
    },
    {
        "id": "hk_hibor_3m",
        "name": "香港 3M HIBOR",
        "region": "HK",
        "category": "流动性",
        "unit": "%",
        "source_name": "香港金融管理局 (HKMA Open API)",
        "source_url": "https://apidocs.hkma.gov.hk/documentation/market-data-and-statistics/daily-monetary-statistics/daily-figures-interbank-liquidity/",
        "hkma_key": "hk_hibor_3m",
        "impact_summary": (
            "反映香港银行间中期资金成本与企业融资利率水平。与短端美债的利差决定港元套息流向"
            "及外资配置亚太半导体与大中华区科技资产的资金成本。"
        ),
    },
    {
        "id": "cn_cpi",
        "name": "中国 CPI 同比",
        "region": "CN",
        "category": "通胀",
        "unit": "%",
        "source_name": "国家统计局",
        "source_url": "https://data.stats.gov.cn/",
        "ak_kind": "cn_cpi",
        "impact_summary": (
            "反映中国内需修复与消费物价弹性。CPI 温和回升提振消费电子及大中华区终端需求预期，"
            "偏弱则强化稳增长与逆周期政策发力预期。"
        ),
    },
    {
        "id": "cn_lpr_1y",
        "name": "中国 1 年期 LPR",
        "region": "CN",
        "category": "利率",
        "unit": "%",
        "source_name": "中国人民银行 / 全国银行间同业拆借中心",
        "source_url": "https://www.pbc.gov.cn/",
        "ak_kind": "cn_lpr_1y",
        "impact_summary": (
            "中国企业中短期贷款定价基准。1Y LPR 下调降低实体融资成本，"
            "有利于制造业与半导体设备供应链资本开支预期改善。"
        ),
    },
    {
        "id": "cn_lpr_5y",
        "name": "中国 5 年期 LPR",
        "region": "CN",
        "category": "利率",
        "unit": "%",
        "source_name": "中国人民银行 / 全国银行间同业拆借中心",
        "source_url": "https://www.pbc.gov.cn/",
        "ak_kind": "cn_lpr_5y",
        "impact_summary": (
            "中国中长期贷款与居民房贷基准利率。下调有助于缓释居民偿债负担、"
            "提振大中华区消费电子与上游晶圆代工及存储芯片需求景气。"
        ),
    },
]

_SPEC_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in _INDICATOR_SPECS}

# ───────────────────────── 缓存管理 ─────────────────────────
_overview_cache: tuple[float, dict[str, Any]] | None = None
_loop_locks: dict[int, asyncio.Lock] = {}
_tried: dict[str, float] = {}  # last attempt by indicator, also failed ones
_refreshing: set[asyncio.Task[Any]] = set()  # keeps running tasks alive


def _get_lock() -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    lock = _loop_locks.get(loop_id)
    if lock is None:
        lock = asyncio.Lock()
        _loop_locks[loop_id] = lock
    return lock


def clear_macro_cache() -> None:
    """清空宏观概览内存缓存（便于强制刷新或单测隔离）。"""
    global _overview_cache
    _overview_cache = None
    _tried.clear()


# ───────────────────────── 纯函数解析与变换 ─────────────────────────
def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    text = str(val).strip().rstrip("%").replace(",", "")
    if not text or text in {".", "-", "--", "N/A", "nan", "NaN", "None"}:
        return None
    try:
        f = float(text)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _normalize_date(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date().isoformat()
    if isinstance(raw, date):
        return raw.isoformat()
    text = str(raw).strip()
    if not text:
        return None
    # 处理如 "2026年02月份" / "2026/02/01" / "2026-02-01" / "2026-02"
    cleaned = (
        text.replace("/", "-")
        .replace("年", "-")
        .replace("月份", "")
        .replace("月", "-")
        .replace("日", "")
        .strip("-")
    )
    parts = [p for p in cleaned.split("-") if p]
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{int(parts[0]):04d}-{int(parts[1]):02d}-01"
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        day_part = parts[2][:2]
        if day_part.isdigit():
            return f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(day_part):02d}"
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return text[:10]
    return None


def _month_number(day: str) -> int:
    return int(day[:4]) * 12 + int(day[5:7])


def transform_fred_series(
    points: list[dict[str, Any]], units: str = "lin"
) -> list[dict[str, Any]]:
    """对按日期升序的 FRED 原始观测序列执行单位变换（纯函数，便于测试）。

    - lin: 保持原值
    - chg: 相邻观测值差值（适用于 PAYEMS → 月度非农新增就业）
    - pc1: 同比增长率 %（适用于 CPIAUCSL → CPI 同比；只和前一年同月比，那个月没有发布就跳过）
    """
    dedup: dict[str, float] = {}
    for p in points:
        d = _normalize_date(p.get("date"))
        v = _to_float(p.get("value"))
        if d is not None and v is not None:
            dedup[d] = v

    ordered = sorted(dedup.items(), key=lambda kv: kv[0])
    mode = (units or "lin").lower()
    if mode == "lin":
        return [{"date": d, "value": round(v, 4)} for d, v in ordered]

    if mode == "chg":
        out: list[dict[str, Any]] = []
        for i in range(1, len(ordered)):
            prev_date, prev_val = ordered[i - 1]
            curr_date, curr_val = ordered[i]
            # Across an unpublished month this would be a change of several months.
            if _month_number(curr_date) - _month_number(prev_date) != 1:
                continue
            out.append({"date": curr_date, "value": round(curr_val - prev_val, 3)})
        return out

    if mode == "pc1":
        by_ym: dict[tuple[int, int], float] = {}
        for d, v in ordered:
            by_ym[(int(d[:4]), int(d[5:7]))] = v
        out_pc1: list[dict[str, Any]] = []
        for d, v in ordered:
            yr, mo = int(d[:4]), int(d[5:7])
            prev = by_ym.get((yr - 1, mo))
            if prev is not None and prev != 0:
                pct = (v / prev - 1.0) * 100.0
                out_pc1.append({"date": d, "value": round(pct, 2)})
        return out_pc1

    raise ValueError(f"不支持的 FRED units 变换模式: {units}")


def parse_fred_observations(
    payload: dict[str, Any], *, apply_units: str = "lin"
) -> list[dict[str, Any]]:
    """解析 FRED observations JSON（自动跳过 '.' 缺失值，按日期升序，可选执行单位变换）。"""
    observations = payload.get("observations") if isinstance(payload, dict) else None
    if not isinstance(observations, list):
        return []
    raw_points: list[dict[str, Any]] = []
    for obs in observations:
        if not isinstance(obs, dict):
            continue
        d = _normalize_date(obs.get("date"))
        v = _to_float(obs.get("value"))
        if d is not None and v is not None:
            raw_points.append({"date": d, "value": v})
    return transform_fred_series(raw_points, units=apply_units)


def parse_hkma_hibor(payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """解析香港金管局 HKMA Open API 银行同业流动资金 JSON（纯函数，防御性兼容多字段别名）。

    返回 ``{"hk_hibor_1m": [...], "hk_hibor_3m": [...], "hk_hibor_overnight": [...]}``，
    每条序列按日期升序排列。
    """
    result = payload.get("result") if isinstance(payload, dict) else None
    records = result.get("records") if isinstance(result, dict) else None
    if not isinstance(records, list):
        return {"hk_hibor_1m": [], "hk_hibor_3m": [], "hk_hibor_overnight": []}

    field_aliases: dict[str, tuple[str, ...]] = {
        "hk_hibor_1m": ("hibor_fixing_1m", "ir_1m_hibor", "hibor_1m"),
        "hk_hibor_3m": ("hibor_fixing_3m", "ir_3m_hibor", "hibor_3m"),
        "hk_hibor_overnight": (
            "hibor_overnight",
            "ir_overnight_hibor",
            "hibor_fixing_on",
        ),
    }
    buckets: dict[str, dict[str, float]] = {k: {} for k in field_aliases}

    for rec in records:
        if not isinstance(rec, dict):
            continue
        d = _normalize_date(rec.get("end_of_date") or rec.get("date"))
        if d is None:
            continue
        for key, aliases in field_aliases.items():
            for col in aliases:
                if col in rec:
                    val = _to_float(rec.get(col))
                    if val is not None:
                        buckets[key][d] = round(val, 4)
                        break

    return {
        key: [{"date": d, "value": v} for d, v in sorted(series.items())]
        for key, series in buckets.items()
    }


# ───────────────────────── 在线数据源拉取器 ─────────────────────────
async def fetch_fred_series(
    series_id: str,
    *,
    units: str = "lin",
    limit: int = 24,
    timeout: float = sources.TIMEOUT,
) -> list[dict[str, Any]]:
    """通过美联储 FRED API 拉取宏观序列；未配置 FRED_API_KEY 或网络异常时返回空列表。"""
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if not api_key or not series_id:
        return []
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "sort_order": "desc",
        "limit": limit,
        "units": units,
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(FRED_OBSERVATIONS_URL, params=params)
        if resp.status_code != 200:
            return []
        pts = parse_fred_observations(resp.json(), apply_units="lin")
        return [
            p
            for p in pts
            if isinstance(p.get("value"), (int, float))
            and is_sane_fred_value(series_id.strip().upper(), float(p["value"]))
        ]
    except Exception:
        return []


async def fetch_yahoo_yield_series(
    symbol: str, *, days: int = 90, timeout: float = 8.0
) -> list[dict[str, Any]]:
    """通过 Data/providers/yahoo_us.py::fetch_daily_bars 拉取美债收益率历史序列。"""
    today = datetime.now(SHANGHAI).date()
    start = today - timedelta(days=days)
    try:
        bars = await fetch_daily_bars(symbol, start, today, timeout=timeout)
    except Exception:
        return []
    points: list[dict[str, Any]] = []
    for bar in bars:
        d = _normalize_date(bar.get("date"))
        v = _to_float(bar.get("close"))
        if d is None or v is None:
            continue
        # 防御性处理 Yahoo 偶发 10x 报价（如 42.5 代表 4.25%）
        normalized = v / 10.0 if v > 25.0 else v
        points.append({"date": d, "value": round(normalized, 3)})
    return points[-30:]


async def fetch_hkma_hibor(timeout: float = 8.0) -> dict[str, list[dict[str, Any]]]:
    """实时拉取香港金管局 HKMA Open API 的 HIBOR 序列（免费免 Key）。"""
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(HKMA_HIBOR_URL)
        if resp.status_code != 200:
            return {}
        return parse_hkma_hibor(resp.json())
    except Exception:
        return {}


def _extract_dataframe_series(
    df: Any,
    date_candidates: tuple[str, ...],
    value_candidates: tuple[str, ...],
    *,
    tail_n: int = 24,
) -> list[dict[str, Any]]:
    """防御性解析 AKShare 返回的 DataFrame 为升序 [{date, value}]。"""
    if df is None or not hasattr(df, "columns") or getattr(df, "empty", True):
        return []
    cols = [str(c) for c in df.columns]
    date_col = next((c for c in date_candidates if c in cols), None)
    val_col = next((c for c in value_candidates if c in cols), None)
    if date_col is None or val_col is None:
        return []

    dedup: dict[str, float] = {}
    for _, row in df.iterrows():
        d = _normalize_date(row.get(date_col))
        v = _to_float(row.get(val_col))
        if d is not None and v is not None:
            dedup[d] = round(v, 3)
    ordered = [{"date": d, "value": v} for d, v in sorted(dedup.items())]
    return ordered[-tail_n:]


async def fetch_cn_cpi_akshare() -> list[Point]:
    frame = await ak_call("macro_china_cpi", timeout=AK_TIMEOUT)
    return _extract_dataframe_series(
        frame,
        date_candidates=("月份", "日期", "发布日期", "date"),
        value_candidates=("全国-同比增长", "今值", "同比增长", "value"),
    )


async def fetch_lpr_akshare(column: str) -> list[Point]:
    frame = await ak_call("macro_china_lpr", timeout=AK_TIMEOUT)
    return _extract_dataframe_series(
        frame, date_candidates=("TRADE_DATE", "日期"), value_candidates=(column,)
    )


# ───────────────────────── 持仓传导影响匹配 ─────────────────────────
_SENSITIVITY_ORDER = {"高": 0, "中": 1, "低": 2}

_SECTOR_RULES: dict[str, dict[str, tuple[str, str]]] = {
    "us_rate": {
        "Semiconductors": (
            "高",
            "高估值 AI 芯片与算力板块对联邦基金利率和贴现率高度敏感",
        ),
        "Cloud & Software": (
            "高",
            "长久期 SaaS/云现金流估值受政策利率路径直接压制或提振",
        ),
        "Internet & AI": ("高", "AI 资本开支回报与广告估值倍数随美元利率波动显著"),
        "Semicap Equipment": ("高", "晶圆厂资本开支融资成本对美元政策利率敏感"),
        "Consumer Tech": ("中", "消费硬件估值与居民消费信贷成本受美国利率环境传导"),
        "Foundry": ("中", "全球美元定价晶圆代工估值与下游扩产节奏受利率影响"),
        "Memory": ("中", "存储芯片周期与资本密集型扩产受融资利率牵动"),
    },
    "us_cpi": {
        "Semiconductors": (
            "高",
            "通胀超预期直接推高美债收益率，触发科技算力板块估值重定价",
        ),
        "Cloud & Software": (
            "高",
            "CPI 上行延后降息预期，对高倍数软件资产估值构成压力",
        ),
        "Internet & AI": ("高", "通胀黏性影响广告主预算及高估值互联网成长股折现率"),
        "Consumer Tech": (
            "高",
            "物价压力与美联储紧缩预期双向影响终端消费电子需求与估值",
        ),
        "Semicap Equipment": (
            "中",
            "上游设备交付与下游晶圆厂投资预期受宏观通胀周期传导",
        ),
        "Foundry": ("中", "终端芯片需求预期与估值分母同步受美国通胀数据扰动"),
        "Memory": ("中", "消费及服务器需求预期随通胀与利率再定价波动"),
    },
    "us_10y": {
        "Semiconductors": (
            "高",
            "10Y 美债为权益 DCF 定价核心分母，收益率急升压制芯片估值",
        ),
        "Cloud & Software": (
            "高",
            "长久期云软件自由现金流贴现对 10Y 收益率变动极为敏感",
        ),
        "Internet & AI": ("高", "长端无风险利率变动直接牵动大型 AI 平台估值中枢"),
        "Semicap Equipment": ("高", "半导体设备属高久期资本品，对 10Y 利率波动敏感"),
        "Foundry": ("中", "跨国代工龙头外资估值定价紧密锚定 10 年期美债收益率"),
        "Consumer Tech": (
            "中",
            "大型消费科技股息/回购吸引力与 10Y 美债收益率存在比价效应",
        ),
        "Memory": ("中", "长端利率上行抬高行业资金成本并压制周期股风险偏好"),
    },
    "us_3m": {
        "Semiconductors": ("中", "短端利率与 10Y−3M 曲线形态影响科技成长板块风险偏好"),
        "Cloud & Software": (
            "中",
            "短端无风险收益抬升分流权益流动性，压制中小盘与软件估值",
        ),
        "Internet & AI": ("中", "短端利率预期变化牵动美股流动性与对冲资金成本"),
        "Consumer Tech": ("中", "短端货币市场利率影响企业现金回报与消费信贷利率"),
        "Semicap Equipment": ("低", "曲线倒挂信号通过下游资本开支预期向设备端滞后传导"),
        "Foundry": ("低", "短端美元资金利率间接影响亚太科技板块跨境资金流"),
        "Memory": ("低", "短端流动性变化通过库存融资周期间接影响存储板块"),
    },
    "us_nfp": {
        "Consumer Tech": ("高", "非农就业冷暖直接决定居民收入预期与消费电子终端景气"),
        "Cloud & Software": ("高", "就业与企业扩张节奏直接关联 SaaS 席位与企业云支出"),
        "Internet & AI": ("高", "宏观就业韧性支撑数字广告投放与商业化需求"),
        "Semiconductors": (
            "中",
            "过热引发鹰派加息定价、骤冷则引发衰退与算力资本开支担忧",
        ),
        "Foundry": ("中", "全球终端电子需求预期随美国就业与消费景气度联动"),
        "Memory": ("中", "PC/手机终端需求与服务器采购周期对宏观就业变化敏感"),
        "Semicap Equipment": ("低", "通过下游晶圆厂产能利用率中长期传导至设备订单"),
    },
    "us_unemployment": {
        "Consumer Tech": ("高", "失业率快速上行触发消费电子换机需求放缓担忧"),
        "Internet & AI": ("高", "劳动力市场走弱直接影响广告主投放与消费互联网活跃度"),
        "Cloud & Software": ("中", "企业裁员周期与 IT 预算收缩滞后传导至云软件增速"),
        "Semiconductors": ("中", "触发萨姆规则衰退担忧时高贝塔半导体板块回撤风险放大"),
        "Foundry": ("中", "下游终端需求预期走弱可能压低晶圆代工稼动率预期"),
        "Memory": ("中", "存储价格高度顺周期，衰退担忧易压制现货报价预期"),
        "Semicap Equipment": ("低", "宏观失业率变化经由晶圆厂资本开支预算滞后传导"),
    },
    "hk_hibor_1m": {
        "Foundry": (
            "高",
            "亚太离岸流动性与港元拆息联动外资对台积电等亚洲芯片龙头风险偏好",
        ),
        "Consumer Tech": (
            "中",
            "港元与美元短端流动性影响大中华区渠道融资及亚太权益资金流",
        ),
        "Semiconductors": ("中", "亚洲交易时段美元/港元资金面波动传导至全球科技链情绪"),
        "Memory": ("中", "离岸流动性松紧影响亚太半导体供应链估值与风险偏好"),
        "Semicap Equipment": ("低", "通过亚太晶圆厂区域资金环境产生间接情绪联动"),
    },
    "hk_hibor_3m": {
        "Foundry": (
            "高",
            "3M HIBOR 反映香港及亚太中期融资成本，直接牵动区域半导体外资配置",
        ),
        "Consumer Tech": ("中", "中期资金成本影响香港与大中华区高端消费电子终端需求"),
        "Semiconductors": ("中", "港美利差变化影响跨市场套息资金与科技板块流动性"),
        "Memory": ("中", "亚太供应链企业季度流动资金成本与 3M 拆息密切相关"),
        "Semicap Equipment": ("低", "间接反映亚太科技资本市场风险偏好与估值折价水平"),
    },
    "cn_cpi": {
        "Consumer Tech": (
            "高",
            "中国消费物价与内需弹性直接关联大中华区智能手机及硬件销量",
        ),
        "Foundry": ("高", "中国终端电子与汽车芯片需求复苏直接提振晶圆代工产能利用率"),
        "Semicap Equipment": (
            "高",
            "中国区晶圆厂成熟制程扩产节奏对设备厂商营收占比显著",
        ),
        "Memory": ("中", "中国手机与数据中心需求修复直接支撑 DRAM/NAND 周期景气"),
        "Semiconductors": (
            "中",
            "中国区数据中心与终端芯片需求波动对海外芯片龙头营收有传导",
        ),
    },
    "cn_lpr_1y": {
        "Semicap Equipment": (
            "高",
            "1Y LPR 下调降低中国晶圆厂与制造业融资成本，利好设备资本开支",
        ),
        "Consumer Tech": ("高", "信贷宽松与促销政策共振改善中国消费电子终端需求"),
        "Foundry": ("中", "中国下游芯片设计企业融资成本下降有助于订单回暖"),
        "Memory": ("中", "国内服务器与终端厂商补库意愿随短期融资利率下行改善"),
        "Semiconductors": ("中", "大中华区产业链流动性改善间接支撑全球半导体景气度"),
    },
    "cn_lpr_5y": {
        "Consumer Tech": (
            "高",
            "5Y LPR 下调缓释居民房贷压力，释放中高端消费电子购买力",
        ),
        "Foundry": ("中", "居民与企业中长期信心修复带动大中华区消费芯片出货回暖"),
        "Semicap Equipment": ("中", "中长期项目贷款成本下行利好半导体晶圆厂重资产扩产"),
        "Memory": ("中", "地产与大宗消费企稳改善手机及 PC 终端存储需求预期"),
        "Semiconductors": ("低", "通过中国区宏观内需预期向全球半导体板块间接传导"),
    },
}


def match_indicator_holdings(
    indicator_id: str,
    portfolios: list[Portfolio] | None = None,
    *,
    portfolios_path: Path = DEFAULT_PORTFOLIOS_PATH,
) -> list[dict[str, Any]]:
    """根据 config/portfolios.yaml 动态匹配单个宏观指标关联的组合持仓与传导敏感度。"""
    if portfolios is None:
        try:
            portfolios = load_portfolios(portfolios_path)
        except Exception:
            return []

    rules = _SECTOR_RULES.get(indicator_id, {})
    spec = _SPEC_BY_ID.get(indicator_id, {})
    region = str(spec.get("region", "US"))
    default_note = (
        f"受 {region} 宏观{spec.get('category', '指标')}变动经估值与需求渠道间接传导"
    )

    matched: list[dict[str, Any]] = []
    for pf in portfolios:
        for h in pf.holdings:
            rule = rules.get(h.sector)
            if rule is None:
                # 对于自定义组合中未登记 sector 的持仓，保留默认低敏感度映射，不遗漏真实持仓
                if rules and h.sector:
                    continue
                sensitivity, note = "低", default_note
            else:
                sensitivity, note = rule
            matched.append(
                {
                    "symbol": h.symbol,
                    "name": h.name,
                    "portfolio_name": pf.name,
                    "weight": round(float(h.weight), 4),
                    "sensitivity": sensitivity,
                    "note": note,
                }
            )

    matched.sort(
        key=lambda item: (
            _SENSITIVITY_ORDER.get(item["sensitivity"], 9),
            -float(item["weight"]),
            item["symbol"],
        )
    )
    return matched


# ───────────────────────── 宏观日历与倒计时 ─────────────────────────
def _parse_release_datetime(item: dict[str, Any]) -> datetime | None:
    raw = item.get("release_time_bj")
    if raw:
        try:
            dt = datetime.fromisoformat(str(raw))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=SHANGHAI)
        except ValueError:
            pass
    rdate = _normalize_date(item.get("release_date"))
    if rdate:
        try:
            d = date.fromisoformat(rdate)
            return datetime(d.year, d.month, d.day, 20, 30, tzinfo=SHANGHAI)
        except ValueError:
            return None
    return None


def _format_countdown(days_left: int, hours_left: int) -> str:
    if days_left <= 0 and hours_left <= 0:
        return "不足 1 小时"
    if days_left <= 0:
        return f"{hours_left} 小时后"
    if hours_left <= 0:
        return f"{days_left} 天后"
    return f"{days_left} 天 {hours_left} 小时后"


def build_macro_calendar(
    *,
    now: datetime | None = None,
    calendar_path: Path = DEFAULT_CALENDAR_PATH,
    upcoming_limit: int = 8,
    recent_limit: int = 6,
) -> dict[str, Any]:
    """根据 config/macro_calendar.yaml 动态计算未来宏观事件倒计时及近期已公布事件。"""
    ref_now = now or datetime.now(SHANGHAI)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=SHANGHAI)
    else:
        ref_now = ref_now.astimezone(SHANGHAI)

    try:
        items = load_macro_calendar(calendar_path)
    except Exception:
        items = []

    upcoming: list[tuple[datetime, dict[str, Any]]] = []
    recent: list[tuple[datetime, dict[str, Any]]] = []

    for item in items:
        release_dt = _parse_release_datetime(item)
        if release_dt is None:
            continue
        release_dt_bj = release_dt.astimezone(SHANGHAI)
        delta_seconds = int((release_dt_bj - ref_now).total_seconds())
        is_upcoming = delta_seconds > 0

        if is_upcoming:
            days_left = delta_seconds // 86_400
            hours_left = (delta_seconds % 86_400) // 3_600
            countdown_label = _format_countdown(days_left, hours_left)
        else:
            days_left = 0
            hours_left = 0
            countdown_label = "已公布"

        entry: dict[str, Any] = {
            "macro_id": str(item.get("macro_id", "")),
            "category": str(item.get("category", "MACRO")).upper(),
            "title": str(item.get("title", "")),
            "release_date": str(item.get("release_date", ""))[:10],
            "release_time_bj": release_dt_bj.isoformat(timespec="seconds"),
            "status": "upcoming" if is_upcoming else "released",
            "days_left": days_left,
            "hours_left": hours_left,
            "countdown_label": countdown_label,
            "previous": item.get("previous"),
            "forecast": item.get("forecast"),
            "actual": None if is_upcoming else item.get("actual"),
            "unit": str(item.get("unit", "")),
            "related_symbols": [
                str(s).upper() for s in (item.get("related_symbols") or [])
            ],
            "affected_sectors": list(item.get("affected_sectors") or []),
            "source_name": str(item.get("source_name", "")),
            "source_url": str(item.get("source_url", "")),
        }

        if is_upcoming:
            upcoming.append((release_dt_bj, entry))
        else:
            recent.append((release_dt_bj, entry))

    upcoming.sort(key=lambda pair: pair[0])
    recent.sort(key=lambda pair: pair[0], reverse=True)

    upcoming_list = [e for _, e in upcoming[:upcoming_limit]]
    recent_list = [e for _, e in recent[:recent_limit]]

    return {
        "as_of": ref_now.isoformat(timespec="seconds"),
        "next_release": upcoming_list[0] if upcoming_list else None,
        "upcoming_releases": upcoming_list,
        "recent_releases": recent_list,
    }


# ───────────────────────── 指标构建与总览聚合 ─────────────────────────
def _max_age_days_for_spec(spec: dict[str, Any]) -> int:
    if "fred_series" in spec:
        return 10 if spec["fred_series"] == "DFEDTARU" else 80
    if "yahoo_symbol" in spec or "hkma_key" in spec:
        return 10
    return 80 if spec.get("ak_kind") == "cn_cpi" else 45


def _is_monthly_indicator(spec: dict[str, Any]) -> bool:
    if "fred_series" in spec:
        return spec["fred_series"] != "DFEDTARU"
    return spec.get("ak_kind") == "cn_cpi"


def _is_stale_observation(
    as_of: str | None, max_age_days: int, *, ref_today: date | None = None
) -> bool:
    if not as_of:
        return False
    try:
        obs_date = date.fromisoformat(as_of[:10])
    except ValueError:
        return False
    today_d = ref_today or sources.today()
    return (today_d - obs_date).days > max_age_days


def _build_indicator(
    spec: dict[str, Any],
    live: LiveSeries | None,
    portfolios: list[Portfolio],
    *,
    ref_today: date | None = None,
) -> dict[str, Any]:
    # Never substitute stored numbers: the page names official sources.
    history = live.points[-30:] if live else []
    value = round(float(history[-1]["value"]), 4) if history else None
    previous: float | None = None
    if len(history) >= 2:
        if _is_monthly_indicator(spec):
            d_curr = str(history[-1]["date"])
            d_prev = str(history[-2]["date"])
            if (
                len(d_curr) >= 7
                and len(d_prev) >= 7
                and _month_number(d_curr) - _month_number(d_prev) == 1
            ):
                previous = round(float(history[-2]["value"]), 4)
        else:
            previous = round(float(history[-2]["value"]), 4)
    change = (
        round(value - previous, 4)
        if value is not None and previous is not None
        else None
    )
    as_of = str(history[-1]["date"]) if history else None

    return {
        "id": spec["id"],
        "name": spec["name"],
        "region": spec["region"],
        "category": spec["category"],
        "value": value,
        "previous": previous,
        "change": change,
        "unit": spec["unit"],
        "as_of": as_of,
        "live": bool(history),
        "stale": _is_stale_observation(
            as_of, _max_age_days_for_spec(spec), ref_today=ref_today
        ),
        "source_name": live.source_name if live else spec["source_name"],
        "source_url": live.source_url if live else spec["source_url"],
        "history": history,
        "impact_summary": spec["impact_summary"],
        "affected_holdings": match_indicator_holdings(spec["id"], portfolios),
    }


def _compute_yield_spread(indicators: list[dict[str, Any]]) -> dict[str, Any] | None:
    by_id = {ind["id"]: ind for ind in indicators}
    us_10y = by_id["us_10y"]["value"]
    us_3m = by_id["us_3m"]["value"]
    if us_10y is None or us_3m is None:
        return None
    spread = round(us_10y - us_3m, 3)
    inverted = spread < 0
    return {
        "spread": spread,
        "bps": round(spread * 100.0, 1),
        "us_10y": us_10y,
        "us_3m": us_3m,
        "unit": "%",
        "inverted": inverted,
        "status_label": "曲线倒挂（衰退预警）" if inverted else "正常斜率",
    }


def _fred_sources(feeds: Feeds, spec: dict[str, Any]) -> list[Source]:
    series_id, units = spec["fred_series"], spec["fred_units"]
    page = f"https://fred.stlouisfed.org/series/{series_id}"
    daily = series_id == "DFEDTARU"

    async def with_key() -> list[Point]:
        points = await fetch_fred_series(
            series_id, units=units, limit=1000 if daily else 24
        )
        return sources.rate_changes(points) if daily else points

    async def from_csv() -> list[Point]:
        # Rates: back to the last curated step, so no later change is missed.
        # Others: three years, a yearly change needs the same month one year earlier.
        last_step = date.fromisoformat(FOMC_RATE_TIMELINE[-1]["date"])
        days = (sources.today() - last_step).days + 60 if daily else 1100
        points = await feeds.fred_csv(series_id, days)
        if daily:
            return sources.rate_changes(points)
        return transform_fred_series(points, units=units)

    chain = [
        Source(f"FRED {series_id}", page, with_key),
        Source(f"FRED {series_id}", page, from_csv),
    ]
    if daily:

        async def from_nyfed() -> list[Point]:
            return sources.rate_changes(await feeds.nyfed_target())

        url = "https://www.newyorkfed.org/markets/reference-rates/effr"
        chain.append(Source("纽约联储 (New York Fed)", url, from_nyfed))
    else:
        bls_id = spec["bls_series"]

        async def from_bls() -> list[Point]:
            return transform_fred_series(await feeds.bls(bls_id), units=units)

        url = f"https://data.bls.gov/timeseries/{bls_id}"
        chain.append(Source("美国劳工统计局 (BLS)", url, from_bls))
    return chain


def _yield_sources(feeds: Feeds, spec: dict[str, Any]) -> list[Source]:
    symbol = spec["yahoo_symbol"]
    # ^IRX quotes the discount rate, so the other sources must use it as well.
    kind, column, series_id = (
        ("daily_treasury_yield_curve", "10 Yr", "DGS10")
        if symbol == "^TNX"
        else ("daily_treasury_bill_rates", "13 WEEKS BANK DISCOUNT", "DTB3")
    )
    return [
        Source(
            f"Yahoo Finance ({symbol})",
            spec["source_url"],
            lambda: fetch_yahoo_yield_series(symbol),
        ),
        Source(
            "美国财政部 (U.S. Treasury)",
            "https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics",
            lambda: feeds.treasury(kind, column),
        ),
        Source(
            f"FRED {series_id}",
            f"https://fred.stlouisfed.org/series/{series_id}",
            lambda: feeds.fred_csv(series_id, 90),
        ),
    ]


def _hibor_sources(feeds: Feeds, tenor: str) -> list[Source]:
    async def daily() -> list[Point]:
        return (await fetch_hkma_hibor()).get(f"hk_hibor_{tenor}", [])

    page = "https://apidocs.hkma.gov.hk/documentation/market-data-and-statistics/"
    hkma = Source(
        "香港金融管理局 (HKMA)",
        page + "daily-monetary-statistics/daily-figures-interbank-liquidity/",
        daily,
    )
    eastmoney = Source(
        "东方财富（非官方）",
        "https://data.eastmoney.com/shibor/shibor/005,HKD,203.html",
        lambda: feeds.hibor_eastmoney("201" if tenor == "1m" else "203"),
    )
    bulletin = Source(
        "香港金融管理局月报 (HKMA)",
        page + "monthly-statistical-bulletin/er-ir/hk-interbank-ir-daily/",
        lambda: feeds.hibor_bulletin(tenor),
    )
    # The daily HKMA feed has no 3-month rate, and the bulletin lags by up to a month.
    return [hkma, eastmoney, bulletin] if tenor == "1m" else [eastmoney, bulletin]


def _cn_sources(feeds: Feeds, kind: str) -> list[Source]:
    if kind == "cn_cpi":
        return [
            Source(
                "东方财富（国家统计局数据）",
                "https://data.eastmoney.com/cjsj/cpi.html",
                feeds.cn_cpi_eastmoney,
            ),
            Source("OECD", "https://data-explorer.oecd.org/", feeds.cn_cpi_oecd),
            Source(
                "AKShare",
                "https://akshare.akfamily.xyz/",
                fetch_cn_cpi_akshare,
                AK_TIMEOUT,
            ),
        ]
    tenor, column = ("1Y", "LPR1Y") if kind == "cn_lpr_1y" else ("5Y", "LPR5Y")
    return [
        Source(
            "中国货币网（全国银行间同业拆借中心）",
            "https://www.chinamoney.com.cn/chinese/bklpr/",
            lambda: feeds.lpr_chinamoney(tenor),
        ),
        Source(
            "东方财富（非官方）",
            "https://data.eastmoney.com/cjsj/globalRateLPR.html",
            lambda: feeds.lpr_eastmoney(column),
        ),
        Source(
            "AKShare",
            "https://akshare.akfamily.xyz/",
            lambda: fetch_lpr_akshare(column),
            AK_TIMEOUT,
        ),
    ]


def _sources_for(feeds: Feeds, spec: dict[str, Any]) -> tuple[list[Source], int]:
    """The sources of an indicator, and how old its latest point may be in days."""
    age = _max_age_days_for_spec(spec)
    if "fred_series" in spec:
        # A month is dated on its first day and published up to six weeks after it ends.
        return _fred_sources(feeds, spec), age
    if "yahoo_symbol" in spec:
        return _yield_sources(feeds, spec), age
    if "hkma_key" in spec:
        return _hibor_sources(feeds, spec["hkma_key"].rsplit("_", 1)[1]), age
    return _cn_sources(feeds, spec["ak_kind"]), age


async def _fetch_live_series(
    specs: list[dict[str, Any]],
) -> dict[str, LiveSeries]:
    """Load these indicators at once. One without a working source is left out."""
    async with httpx.AsyncClient(
        timeout=sources.TIMEOUT, follow_redirects=True
    ) as client:
        feeds = Feeds(client)
        try:
            found = await asyncio.gather(
                *(
                    sources.first_available(chain, max_age_days=age)
                    for chain, age in (_sources_for(feeds, s) for s in specs)
                )
            )
        finally:
            await feeds.close()
    return {
        spec["id"]: live
        for spec, live in zip(specs, found, strict=True)
        if live is not None
    }


def _ttl(spec: dict[str, Any]) -> float:
    monthly = "bls_series" in spec or "ak_kind" in spec
    return MONTHLY_TTL_SECONDS if monthly else DAILY_TTL_SECONDS


async def _refresh(specs: list[dict[str, Any]]) -> dict[str, LiveSeries]:
    global _overview_cache
    found = await _fetch_live_series(specs)
    try:
        await asyncio.to_thread(macro_store.save, found)
    except (sqlite3.Error, OSError) as e:
        logger.warning("macro series were not stored: %s", e)
    _overview_cache = None  # it may have been built while this was still running
    return found


async def _current_series(force: bool) -> dict[str, LiveSeries]:
    """Stored series, after asking the sources of those that are due."""
    stored = await asyncio.to_thread(macro_store.load)
    now = time.time()
    due = [
        spec
        for spec in _INDICATOR_SPECS
        if now - _tried.get(spec["id"], 0.0) >= MIN_REFRESH_SECONDS
        and (
            force
            or spec["id"] not in stored
            or now - stored[spec["id"]].checked_at >= _ttl(spec)
        )
    ]
    current = {key: entry.series for key, entry in stored.items()}
    if not due:
        return current
    _tried.update((spec["id"], now) for spec in due)
    task = asyncio.create_task(_refresh(due))
    _refreshing.add(task)
    task.add_done_callback(_refreshing.discard)
    all_stored = all(spec["id"] in stored for spec in due)
    wait = REFRESH_WAIT_SECONDS if all_stored and not force else None
    done, _ = await asyncio.wait({task}, timeout=wait)
    if done:
        for key, live in task.result().items():
            old = current.get(key)
            if old is None or live.points[-1]["date"] >= old.points[-1]["date"]:
                current[key] = live
    return current


def build_rate_timeline(live: LiveSeries | None) -> list[dict[str, Any]]:
    """The curated steps, then every later change found in the live target rate."""
    steps = [dict(step) for step in FOMC_RATE_TIMELINE]
    level = float(steps[-1]["rate_after"])
    known_until = steps[-1]["date"]
    points = live.points if live else []
    for index, point in enumerate(points):
        value = float(point["value"])
        # The last point carries today's date, not the date of the change.
        day = point.get("since", point["date"])
        if day <= known_until or value == level:
            continue
        if index == 0:  # changed before this series starts: the date is unknown
            level = value
            continue
        bps = round((value - level) * 100)
        steps.append(
            {
                "date": day,
                "action": "hike" if bps > 0 else "cut",
                "bps": bps,
                "rate_after": value,
                "summary": f"目标上限由 {level:.2f}% 调整至 {value:.2f}%（按生效日，来自实时数据）",
            }
        )
        level = value
    return steps


def _cached_overview(force_refresh: bool) -> dict[str, Any] | None:
    if _overview_cache is None:
        return None
    built_at, overview = _overview_cache
    max_age = CACHE_TTL_SECONDS
    if force_refresh:
        max_age = MIN_REFRESH_SECONDS
    elif overview["live_count"] == 0:
        max_age = EMPTY_CACHE_TTL_SECONDS
    elif overview["live_count"] < overview["total_count"]:
        # A missing number is worth another try soon.
        max_age = MIN_REFRESH_SECONDS
    return overview if time.monotonic() - built_at < max_age else None


async def get_macro_overview(force_refresh: bool = False) -> dict[str, Any]:
    """获取宏观监测完整概览（含 5 分钟内存 TTL 缓存、全空结果快速重试与逐源容错降级）。"""
    global _overview_cache
    if (cached := _cached_overview(force_refresh)) is not None:
        return cached

    async with _get_lock():
        if (cached := _cached_overview(force_refresh)) is not None:
            return cached

        try:
            portfolios = load_portfolios(DEFAULT_PORTFOLIOS_PATH)
        except Exception:
            portfolios = []

        live_map = await _current_series(force_refresh)
        indicators = [
            _build_indicator(spec, live_map.get(spec["id"]), portfolios)
            for spec in _INDICATOR_SPECS
        ]

        calendar = build_macro_calendar()
        live_count = sum(1 for ind in indicators if ind["live"])
        overview: dict[str, Any] = {
            "updated_at": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            "live_count": live_count,
            "total_count": len(indicators),
            "yield_spread_10y_3m": _compute_yield_spread(indicators),
            "indicators": indicators,
            "upcoming_releases": calendar["upcoming_releases"],
            "recent_releases": calendar["recent_releases"],
            "rate_timeline": build_rate_timeline(live_map.get("us_rate")),
        }
        _overview_cache = (time.monotonic(), overview)
        return overview


async def get_macro_series(
    indicator_id: str, force_refresh: bool = False
) -> dict[str, Any] | None:
    """获取单个宏观指标详情（含完整历史与持仓传导）；未知 ID 返回 None。"""
    if indicator_id not in _SPEC_BY_ID:
        return None
    overview = await get_macro_overview(force_refresh=force_refresh)
    for item in overview["indicators"]:
        if item["id"] == indicator_id:
            return item
    return None
