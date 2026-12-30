"""CPI / 非农 / FOMC 宏观事件日历监察（冲刺项：官方日历 YAML 打底 + 可选 FRED 实际值补全）。

设计要点：
- 用 config/macro_calendar.yaml 维护官方已公布的确定性日程（不依赖脆弱爬虫）；
- 历史回放时严格无前视：target_day 之后才公布的宏观事件不会出现，且未来日期不会泄露 actual；
- 实时模式支持按窗口提前预警（upcoming）或公布日触发（released），并支持 FRED API 补全最新公布值。
"""

from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from zoneinfo import ZoneInfo

import httpx
import yaml

from Sentinel.schemas import Event

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALENDAR_PATH = PROJECT_ROOT / "config" / "macro_calendar.yaml"
SHANGHAI = ZoneInfo("Asia/Shanghai")

FredFetcher = Callable[[str], Awaitable[Optional[float]]]

# FRED observations API 的 units 转换口径：
# - CPIAUCSL / CPILFESL 原始序列为消费物价指数水平（如 315.6），需用 pc1 转成年同比百分比（YoY %）；
# - PAYEMS 原始序列为非农就业总人口（约 159000 千人），需用 chg 转成单月变动（千人）；
# - 利率与失业率序列本身已是百分比，保持 lin 即可。
FRED_SERIES_UNITS: dict[str, str] = {
    "CPIAUCSL": "pc1",
    "CPILFESL": "pc1",
    "PAYEMS": "chg",
    "FEDFUNDS": "lin",
    "DFEDTARU": "lin",
    "UNRATE": "lin",
    "DGS10": "lin",
    "DGS2": "lin",
}

# 各 FRED 指标在正确 units 口径下的合理数值范围，用于拦截未转换的原始指数/总量等脏数据。
FRED_SANITY_BOUNDS: dict[str, tuple[float, float]] = {
    "CPIAUCSL": (-10.0, 30.0),
    "CPILFESL": (-10.0, 30.0),
    "PAYEMS": (-30000.0, 15000.0),
    "FEDFUNDS": (0.0, 25.0),
    "DFEDTARU": (0.0, 25.0),
    "UNRATE": (0.0, 25.0),
    "DGS10": (0.0, 25.0),
    "DGS2": (0.0, 25.0),
}


def is_sane_fred_value(series_id: str, value: float) -> bool:
    """校验 FRED 观测值是否位于对应指标口径的合理区间内。"""
    if isinstance(value, bool) or not math.isfinite(value):
        return False
    bounds = FRED_SANITY_BOUNDS.get(series_id.strip().upper())
    if bounds is None:
        return True
    lo, hi = bounds
    return lo <= value <= hi


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_macro_calendar(
    path: Path = Path("config/macro_calendar.yaml"),
) -> list[dict[str, Any]]:
    """读取宏观事件日历配置（YAML 或 JSON）。"""
    resolved = _resolve_path(path)
    text = resolved.read_text(encoding="utf-8")
    raw = (
        json.loads(text) if resolved.suffix.lower() == ".json" else yaml.safe_load(text)
    ) or {}
    items = raw.get("events") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"宏观日历格式错误（期望 events 列表）: {resolved}")
    return [dict(item) for item in items]


async def default_fred_latest_pair(
    series_id: str,
) -> tuple[float | None, float | None]:
    """通过美联储 FRED 官方 API 获取序列最新值与前值 (actual, previous)。

    自动按 FRED_SERIES_UNITS 传入 units 参数并执行合理性校验；未配置 FRED_API_KEY 或
    最新值异常时返回 (None, None)。
    """
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    sid = series_id.strip().upper()
    if not api_key or not sid:
        return None, None
    url = "https://api.stlouisfed.org/fred/series/observations"
    params: dict[str, str | int] = {
        "series_id": sid,
        "api_key": api_key,
        "file_type": "json",
        "sort_order": "desc",
        "limit": 5,
        "units": FRED_SERIES_UNITS.get(sid, "lin"),
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, params=params)
        if resp.status_code != 200:
            return None, None
        numeric_values: list[float] = []
        for obs in resp.json().get("observations") or []:
            val = str(obs.get("value", "")).strip()
            if not val or val == ".":
                continue
            try:
                parsed = float(val)
            except ValueError:
                continue
            numeric_values.append(parsed)
            if len(numeric_values) >= 2:
                break
        if not numeric_values:
            return None, None
        latest_raw = numeric_values[0]
        if not is_sane_fred_value(sid, latest_raw):
            return None, None
        actual = round(latest_raw, 2)
        previous: float | None = None
        if len(numeric_values) >= 2 and is_sane_fred_value(sid, numeric_values[1]):
            previous = round(numeric_values[1], 2)
        return actual, previous
    except Exception:
        return None, None


async def default_fred_latest_value(series_id: str) -> float | None:
    """通过美联储 FRED 官方 API 获取序列最新观测值（未配置 FRED_API_KEY 时直接返回 None）。"""
    actual, _ = await default_fred_latest_pair(series_id)
    return actual


def _compute_surprise(actual: Any, forecast: Any) -> float | None:
    if isinstance(actual, (int, float)) and isinstance(forecast, (int, float)):
        return round(float(actual) - float(forecast), 4)
    return None


def _ensure_detected_after_occurred(detected_at: str, occurred_at: str) -> str:
    """保证已公布事件的 detected_at >= occurred_at（满足回放时间单调要求）。"""
    try:
        det_dt = datetime.fromisoformat(detected_at)
        occ_dt = datetime.fromisoformat(occurred_at)
    except ValueError:
        return detected_at
    if det_dt.tzinfo is None:
        det_dt = det_dt.replace(tzinfo=SHANGHAI)
    if occ_dt.tzinfo is None:
        occ_dt = occ_dt.replace(tzinfo=SHANGHAI)
    if det_dt < occ_dt:
        return (occ_dt + timedelta(seconds=15)).isoformat(timespec="seconds")
    return detected_at


def _macro_item_to_event(
    item: dict[str, Any],
    *,
    phase: str,
    detected_at: str,
) -> Event:
    macro_id = str(item["macro_id"])
    category = str(item.get("category", "MACRO")).upper()
    release_date = str(item["release_date"])[:10]
    release_time_bj = str(
        item.get("release_time_bj") or f"{release_date}T20:30:00+08:00"
    )
    actual = item.get("actual")
    forecast = item.get("forecast")
    previous = item.get("previous")
    unit = str(item.get("unit", ""))
    surprise = _compute_surprise(actual, forecast) if phase == "released" else None

    compact = release_date.replace("-", "")
    event_id = (
        f"evt_{compact}_US_{category}_upcoming"
        if phase == "upcoming"
        else f"evt_{compact}_US_{category}"
    )
    title = str(item.get("title") or f"美国 {category} 宏观事件")
    effective_detected_at = (
        _ensure_detected_after_occurred(detected_at, release_time_bj)
        if phase == "released"
        else detected_at
    )

    if phase == "released" and actual is not None:
        comp_parts = [f"公布值 {actual}{unit}"]
        if forecast is not None:
            comp_parts.append(f"预期 {forecast}{unit}")
        if previous is not None:
            comp_parts.append(f"前值 {previous}{unit}")
        if surprise is not None:
            direction = (
                "高于预期"
                if surprise > 0
                else ("低于预期" if surprise < 0 else "符合预期")
            )
            comp_parts.append(f"（{direction} {surprise:+.2f}{unit}）")
        summary = (
            f"{title}："
            + "，".join(comp_parts)
            + "，可能引发长端利率重定价与科技股估值波动。"
        )
    elif phase == "released":
        summary = (
            f"宏观数据发布窗口已到达：{title}（发布时间 {release_time_bj}，暂未获取到官方实际公布值），"
            "请关注官方发布渠道并核查组合利率与科技股敞口。"
        )
    else:
        summary = (
            f"即将迎来高敏感宏观窗口：{title}（计划发布时间 {release_time_bj}），"
            "建议提前核查高估值科技与半导体组合敞口及止损/对冲预案。"
        )

    triggers = [f"macro_{category.lower()}_{phase}"]
    if surprise is not None and abs(surprise) > 0:
        triggers.append("macro_surprise")

    return Event(
        event_id=event_id,
        event_type="macro_event",
        symbol=None,
        related_symbols=[str(s).upper() for s in (item.get("related_symbols") or [])],
        title=title if phase == "released" else f"宏观窗口提醒：{title}",
        summary=summary,
        occurred_at=release_time_bj,
        detected_at=effective_detected_at,
        source_name=str(item.get("source_name") or "Official Macro Calendar"),
        source_url=str(item.get("source_url") or ""),
        raw_data={
            "trading_day": release_date,
            "macro_id": macro_id,
            "macro_node_id": str(item.get("macro_node_id") or f"US_{category}"),
            "category": category,
            "phase": phase,
            "actual": actual if phase == "released" else None,
            "forecast": forecast,
            "previous": previous,
            "surprise": surprise,
            "unit": unit,
            "affected_sectors": list(item.get("affected_sectors") or []),
            "triggers": triggers,
        },
    )


async def detect_macro_events(
    *,
    target_day: date | None = None,
    lookback_days: int = 1,
    upcoming_days: int = 2,
    calendar_path: Path = Path("config/macro_calendar.yaml"),
    detected_at: str | None = None,
    fred_fetcher: FredFetcher | None = None,
    include_upcoming: bool = True,
) -> list[Event]:
    """扫描窗口内的宏观事件（已公布 released + 可选即将公布 upcoming）。

    严格防前视：
    - 仅当 release_date <= ref_day 时才允许作为 released 输出 actual/surprise；
    - 当 release_date > ref_day 且在 upcoming_days 内，仅在 include_upcoming=True 时输出无 actual 的提醒。
    """
    ref_day = target_day or datetime.now(SHANGHAI).date()
    past_start = ref_day - timedelta(days=max(0, lookback_days))
    future_end = ref_day + timedelta(days=max(0, upcoming_days))
    det_ts = detected_at or datetime.now(SHANGHAI).isoformat(timespec="seconds")

    items = load_macro_calendar(calendar_path)
    events: list[Event] = []

    for item in items:
        rdate_str = str(item.get("release_date", ""))[:10]
        if len(rdate_str) < 10:
            continue
        rdate = date.fromisoformat(rdate_str)

        if past_start <= rdate <= ref_day:
            enriched = dict(item)
            # 若实际值缺失且提供了 FRED fetcher（仅在实时非历史或显式传入时尝试补全）
            if (
                enriched.get("actual") is None
                and fred_fetcher is not None
                and enriched.get("fred_series")
            ):
                series_id = str(enriched["fred_series"])
                val = await fred_fetcher(series_id)
                if val is not None and is_sane_fred_value(series_id, val):
                    enriched["actual"] = val
            events.append(
                _macro_item_to_event(enriched, phase="released", detected_at=det_ts)
            )
        elif include_upcoming and ref_day < rdate <= future_end:
            events.append(
                _macro_item_to_event(item, phase="upcoming", detected_at=det_ts)
            )

    events.sort(key=lambda e: (e.occurred_at, e.event_id))
    return events
