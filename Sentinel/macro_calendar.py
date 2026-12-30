"""CPI / 非农 / FOMC 宏观事件日历监察（冲刺项：官方日历 YAML 打底 + 可选 FRED 实际值补全）。

设计要点：
- 用 config/macro_calendar.yaml 维护官方已公布的确定性日程（不依赖脆弱爬虫）；
- 历史回放时严格无前视：target_day 之后才公布的宏观事件不会出现，且未来日期不会泄露 actual；
- 实时模式严格校验 release_time_bj 发布时刻，支持按窗口提前预警（upcoming）、到点待实际值
  （pending_actual）与实际值就绪（released）三阶段独立去重，并通过观测日期下界守卫拦截陈旧 FRED 前值。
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

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_GRAPH_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

FredFetcher = Callable[[str], Awaitable[Optional[float]]]
ReleaseFetcher = Callable[[str, date], Awaitable[Optional[float]]]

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

# 按月度公布（FRED 观测日期记为所属月份 1 日 YYYY-MM-01）的宏观序列集合。
FRED_MONTHLY_SERIES: frozenset[str] = frozenset(
    {
        "CPIAUCSL",
        "CPILFESL",
        "PAYEMS",
        "UNRATE",
        "FEDFUNDS",
    }
)


def is_sane_fred_value(series_id: str, value: float) -> bool:
    """校验 FRED 观测值是否位于对应指标口径的合理区间内。"""
    if isinstance(value, bool) or not math.isfinite(value):
        return False
    bounds = FRED_SANITY_BOUNDS.get(series_id.strip().upper())
    if bounds is None:
        return True
    lo, hi = bounds
    return lo <= value <= hi


def _prev_year_month(yr: int, mo: int) -> tuple[int, int]:
    return (yr - 1, 12) if mo == 1 else (yr, mo - 1)


def min_fred_obs_date_for_release(series_id: str, release_date: date) -> date:
    """计算指定宏观发布日所对应的 FRED 观测值最早合法日期，用于拦截尚未更新的前期陈旧值。

    - 月度序列（CPIAUCSL / CPILFESL / PAYEMS / UNRATE / FEDFUNDS）：
      在 release_date (Y, M) 公布的报告至早对应上一自然月 (prev_Y, prev_M, 1)；
    - 日度政策利率及收益率序列（如 DFEDTARU）：
      FRED 在决议当日或次一生效日更新，故要求 obs_date >= release_date。
    """
    sid = series_id.strip().upper()
    if sid in FRED_MONTHLY_SERIES:
        prev_y, prev_m = _prev_year_month(release_date.year, release_date.month)
        return date(prev_y, prev_m, 1)
    return release_date


def _parse_fredgraph_csv(
    csv_text: str,
    *,
    units: str = "lin",
) -> list[tuple[date, float]]:
    """解析公开免 Key 的 fredgraph.csv 文本并按 units（lin / chg / pc1）转为降序 (date, value)。"""
    raw_by_date: dict[date, float] = {}
    for idx, raw_line in enumerate(csv_text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        if idx == 0 and (
            line.lower().startswith("date,")
            or line.lower().startswith("observation_date,")
        ):
            continue
        parts = line.split(",", 1)
        if len(parts) != 2:
            continue
        d_str, v_str = parts[0].strip()[:10], parts[1].strip()
        if not d_str or not v_str or v_str == ".":
            continue
        try:
            obs_d = date.fromisoformat(d_str)
            val = float(v_str)
        except ValueError:
            continue
        if math.isfinite(val):
            raw_by_date[obs_d] = val

    if not raw_by_date:
        return []

    ordered = sorted(raw_by_date.items(), key=lambda kv: kv[0])
    mode = (units or "lin").lower()

    if mode == "lin":
        transformed = list(ordered)
    elif mode == "chg":
        is_monthly = all(d.day == 1 for d, _ in ordered)
        by_ym = {(d.year, d.month): v for d, v in ordered} if is_monthly else {}
        transformed = []
        for i, (d, v) in enumerate(ordered):
            if is_monthly:
                prev_v = by_ym.get(_prev_year_month(d.year, d.month))
            else:
                prev_v = ordered[i - 1][1] if i > 0 else None
            if prev_v is not None:
                transformed.append((d, v - prev_v))
    elif mode == "pc1":
        by_ym = {(d.year, d.month): v for d, v in ordered}
        transformed = []
        for d, v in ordered:
            base = by_ym.get((d.year - 1, d.month))
            if base is not None and base != 0:
                transformed.append((d, (v / base - 1.0) * 100.0))
    else:
        return []

    transformed.reverse()
    return transformed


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
    *,
    min_obs_date: date | None = None,
) -> tuple[float | None, float | None]:
    """通过美联储 FRED 官方数据源获取序列最新值与前值 (actual, previous)。

    - 配置了 FRED_API_KEY 时请求官方 JSON API（自动携带 FRED_SERIES_UNITS）；
    - 未配置 FRED_API_KEY 时回退到公开 fredgraph.csv 并完成本地单位变换；
    - 若传入 min_obs_date，则最新观测日期早于 min_obs_date（或缺失日期）时返回 (None, None)。
    """
    sid = series_id.strip().upper()
    if not sid:
        return None, None
    units = FRED_SERIES_UNITS.get(sid, "lin")
    api_key = os.environ.get("FRED_API_KEY", "").strip()

    try:
        points: list[tuple[date | None, float]] = []
        if api_key:
            params: dict[str, str | int] = {
                "series_id": sid,
                "api_key": api_key,
                "file_type": "json",
                "sort_order": "desc",
                "limit": 5,
                "units": units,
            }
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(FRED_OBSERVATIONS_URL, params=params)
            if resp.status_code != 200:
                return None, None
            for obs in resp.json().get("observations") or []:
                val = str(obs.get("value", "")).strip()
                if not val or val == ".":
                    continue
                try:
                    parsed = float(val)
                except ValueError:
                    continue
                raw_date = str(obs.get("date", "")).strip()[:10]
                obs_date: date | None = None
                if raw_date:
                    try:
                        obs_date = date.fromisoformat(raw_date)
                    except ValueError:
                        obs_date = None
                points.append((obs_date, parsed))
                if len(points) >= 2:
                    break
        else:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(FRED_GRAPH_CSV_URL, params={"id": sid})
            if resp.status_code != 200:
                return None, None
            csv_points = _parse_fredgraph_csv(resp.text, units=units)
            points = [(d, v) for d, v in csv_points[:2]]

        if not points:
            return None, None
        latest_date, latest_raw = points[0]
        if min_obs_date is not None and (
            latest_date is None or latest_date < min_obs_date
        ):
            return None, None
        if not is_sane_fred_value(sid, latest_raw):
            return None, None
        actual = round(latest_raw, 2)
        previous: float | None = None
        if len(points) >= 2 and is_sane_fred_value(sid, points[1][1]):
            previous = round(points[1][1], 2)
        return actual, previous
    except Exception:
        return None, None


async def default_fred_latest_value(series_id: str) -> float | None:
    """通过美联储 FRED 官方数据源获取序列最新观测值。"""
    actual, _ = await default_fred_latest_pair(series_id)
    return actual


async def default_fred_for_release(
    series_id: str,
    release_date: date,
) -> float | None:
    """获取指定发布日对应的 FRED 实际公布值，自动过滤早于该次发布报告期的陈旧前值。"""
    min_obs = min_fred_obs_date_for_release(series_id, release_date)
    actual, _ = await default_fred_latest_pair(series_id, min_obs_date=min_obs)
    return actual


def _compute_surprise(actual: Any, forecast: Any) -> float | None:
    if isinstance(actual, (int, float)) and isinstance(forecast, (int, float)):
        return round(float(actual) - float(forecast), 4)
    return None


def _parse_bj_datetime(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=SHANGHAI)
    return dt


def _ensure_detected_after_occurred(detected_at: str, occurred_at: str) -> str:
    """保证已到达发布窗口事件的 detected_at >= occurred_at（满足回放时间单调要求）。"""
    try:
        det_dt = _parse_bj_datetime(detected_at)
        occ_dt = _parse_bj_datetime(occurred_at)
    except ValueError:
        return detected_at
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
    raw_actual = item.get("actual")
    if phase == "released" and raw_actual is None:
        phase = "pending_actual"
    actual = raw_actual if phase == "released" else None
    forecast = item.get("forecast")
    previous = item.get("previous")
    unit = str(item.get("unit", ""))
    surprise = _compute_surprise(actual, forecast) if phase == "released" else None

    compact = release_date.replace("-", "")
    if phase == "upcoming":
        event_id = f"evt_{compact}_US_{category}_upcoming"
    elif phase == "pending_actual":
        event_id = f"evt_{compact}_US_{category}_pending"
    else:
        event_id = f"evt_{compact}_US_{category}"

    title = str(item.get("title") or f"美国 {category} 宏观事件")
    effective_detected_at = (
        _ensure_detected_after_occurred(detected_at, release_time_bj)
        if phase in ("released", "pending_actual")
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
    elif phase == "pending_actual":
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
        title=(
            title
            if phase in ("released", "pending_actual")
            else f"宏观窗口提醒：{title}"
        ),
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
            "actual": actual,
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
    release_fetcher: ReleaseFetcher | None = None,
    include_upcoming: bool = True,
) -> list[Event]:
    """扫描窗口内的宏观事件（已公布 released / 到点待实际值 pending_actual / 即将公布 upcoming）。

    严格防前视与防抢跑：
    - 离线仅传 target_day（detected_at=None）时，视观测截止为该交易日收盘后，仅允许 rdate <= target_day；
    - 实时模式（target_day=None）或显式传入 detected_at 时，额外要求 det_dt >= release_time_bj 才进入
      released / pending_actual；若 det_dt < release_time_bj，仅在 include_upcoming=True 且位于预警窗口内
      时输出 upcoming，绝不提前抢跑或伪造未来 detected_at。
    """
    enforce_release_time = target_day is None or detected_at is not None
    if detected_at is not None:
        det_ts = detected_at
        det_dt = _parse_bj_datetime(det_ts)
    elif target_day is not None:
        det_ts = f"{target_day.isoformat()}T23:59:59+08:00"
        det_dt = _parse_bj_datetime(det_ts)
    else:
        now_bj = datetime.now(SHANGHAI).replace(microsecond=0)
        det_dt = now_bj
        det_ts = now_bj.isoformat(timespec="seconds")

    ref_day = target_day or det_dt.astimezone(SHANGHAI).date()
    past_start = ref_day - timedelta(days=max(0, lookback_days))
    future_end = ref_day + timedelta(days=max(0, upcoming_days))

    items = load_macro_calendar(calendar_path)
    events: list[Event] = []

    for item in items:
        rdate_str = str(item.get("release_date", ""))[:10]
        if len(rdate_str) < 10:
            continue
        rdate = date.fromisoformat(rdate_str)
        release_time_bj = str(
            item.get("release_time_bj") or f"{rdate_str}T20:30:00+08:00"
        )
        rel_dt = _parse_bj_datetime(release_time_bj)

        if enforce_release_time and det_dt < rel_dt:
            rel_bj_day = rel_dt.astimezone(SHANGHAI).date()
            if (
                include_upcoming
                and max(rdate, rel_bj_day) >= ref_day
                and rdate <= future_end
            ):
                events.append(
                    _macro_item_to_event(item, phase="upcoming", detected_at=det_ts)
                )
            continue

        if past_start <= rdate <= ref_day:
            enriched = dict(item)
            if (
                enriched.get("actual") is None
                and (fred_fetcher is not None or release_fetcher is not None)
                and enriched.get("fred_series")
            ):
                series_id = str(enriched["fred_series"])
                val = None
                if release_fetcher is not None:
                    val = await release_fetcher(series_id, rdate)
                elif fred_fetcher is default_fred_latest_value:
                    val = await default_fred_for_release(series_id, rdate)
                elif fred_fetcher is not None:
                    val = await fred_fetcher(series_id)
                if val is not None and is_sane_fred_value(series_id, val):
                    enriched["actual"] = val
            phase = (
                "released" if enriched.get("actual") is not None else "pending_actual"
            )
            events.append(
                _macro_item_to_event(enriched, phase=phase, detected_at=det_ts)
            )
        elif include_upcoming and ref_day < rdate <= future_end:
            events.append(
                _macro_item_to_event(item, phase="upcoming", detected_at=det_ts)
            )

    events.sort(key=lambda e: (e.occurred_at, e.event_id))
    return events
