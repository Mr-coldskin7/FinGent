"""全天候哨兵：异动检测（2 倍日波动 / 放量 / 跌破均线）、合并去重与历史数据包加载。

核心设计约束：
- 严格无前视：检测交易日 d 时，只使用 <= d 的历史日线；
- 20 日日波动率取前一日窗口（shift(1)）并由年化 vol20 / sqrt(252) 还原，避免当日极端涨跌污染分母；
- 均线跌破仅在「昨日收盘 >= MA 且今日收盘 < MA」时触发一次，避免连续多日重复报警；
- 同一标的同一交易日命中多条规则合并为 1 条确定性 Event，重复运行结果完全一致。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import pandas as pd

from Data.providers.yahoo_us import fetch_daily_bars
from Live.collect import ET, Fetcher, bars_to_frame, collect
from Quant.features import compute_features
from Sentinel.schemas import Event
from Sentinel.intelligence import article_keys

SHANGHAI = ZoneInfo("Asia/Shanghai")
SQRT_252 = math.sqrt(252.0)

TRIGGER_LABELS = {
    "volatility_2sigma": "涨跌幅超近20日日波动2倍",
    "volume_spike": "成交量异常放大",
    "ma20_breakdown": "向下跌破MA20",
    "ma50_breakdown": "向下跌破MA50",
}


@dataclass(frozen=True)
class DetectorConfig:
    """异动检测阈值配置。"""

    vol_sigma_threshold: float = 2.0
    volume_ratio_threshold: float = 2.0
    check_ma20_breakdown: bool = True
    check_ma50_breakdown: bool = True
    min_history_bars: int = 21


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _market_close_iso(trading_day: date) -> str:
    """美股交易日收盘时刻（美东 16:00）转北京时间 ISO8601。"""
    close_et = datetime.combine(trading_day, time(16, 0), tzinfo=ET)
    return close_et.astimezone(SHANGHAI).isoformat(timespec="seconds")


def deterministic_event_id(
    trading_day: date | str, symbol: str, suffix: str = "anomaly"
) -> str:
    day_str = (
        trading_day.isoformat() if isinstance(trading_day, date) else str(trading_day)
    )
    compact = day_str.replace("-", "")
    return f"evt_{compact}_{symbol.strip().upper()}_{suffix}"


def detect_symbol_anomaly(
    symbol: str,
    bars: pd.DataFrame,
    *,
    target_day: date | None = None,
    detected_at: str | None = None,
    config: DetectorConfig | None = None,
    source_name: str = "Yahoo Finance",
    source_url: str | None = None,
) -> Event | None:
    """对单只股票的日线 DataFrame 执行严格无前视异动检测。

    bars 约定：索引为 datetime.date 升序，列含 open/high/low/close/volume。
    未触发任何规则返回 None；命中一条或多条规则返回合并后的单条 Event。
    """
    cfg = config or DetectorConfig()
    sym = symbol.strip().upper()
    if bars.empty:
        return None

    df = bars.sort_index()
    if target_day is not None:
        df = df.loc[:target_day]
        if df.empty or cast(date, df.index[-1]) != target_day:
            return None

    if len(df) < cfg.min_history_bars:
        return None

    day = cast(date, df.index[-1])
    feats = compute_features(df)
    close_s = df["close"].astype(float)
    volume_s = pd.to_numeric(df["volume"], errors="coerce").astype(float)

    curr_close = _safe_float(close_s.iloc[-1])
    prev_close = _safe_float(close_s.iloc[-2])
    if curr_close is None or prev_close is None or prev_close <= 0:
        return None

    return_1d = curr_close / prev_close - 1.0

    # 规则 1：近 20 日日波动率（使用截至昨日的 20 日窗口，防当日极端走势污染分母）
    vol20_prev_ann = _safe_float(feats["vol20"].iloc[-2])
    daily_vol20_prev = (
        (vol20_prev_ann / SQRT_252)
        if (vol20_prev_ann is not None and vol20_prev_ann > 0)
        else None
    )
    sigma_multiple = (
        abs(return_1d) / daily_vol20_prev
        if (daily_vol20_prev is not None and daily_vol20_prev > 0)
        else None
    )

    # 规则 2：成交量异常（使用截至昨日的 20 日均量作为基线，防当日巨量拉高分母）
    prev_vol_mean = _safe_float(volume_s.iloc[-21:-1].mean())
    curr_vol = _safe_float(volume_s.iloc[-1])
    vol_ratio: float | None = None
    if curr_vol is not None and prev_vol_mean is not None and prev_vol_mean > 0:
        vol_ratio = curr_vol / prev_vol_mean
    else:
        vol_ratio = _safe_float(feats["vol_ratio"].iloc[-1])

    # 规则 3：向下跌破关键均线（昨日收盘 >= 均线 且 今日收盘 < 均线）
    curr_ma20 = _safe_float(feats["ma20"].iloc[-1])
    prev_ma20 = _safe_float(feats["ma20"].iloc[-2])
    curr_ma50 = _safe_float(feats["ma50"].iloc[-1])
    prev_ma50 = _safe_float(feats["ma50"].iloc[-2])

    triggers: list[str] = []
    if sigma_multiple is not None and sigma_multiple > cfg.vol_sigma_threshold:
        triggers.append("volatility_2sigma")
    if vol_ratio is not None and vol_ratio >= cfg.volume_ratio_threshold:
        triggers.append("volume_spike")
    if (
        cfg.check_ma20_breakdown
        and curr_ma20 is not None
        and prev_ma20 is not None
        and prev_close >= prev_ma20
        and curr_close < curr_ma20
    ):
        triggers.append("ma20_breakdown")
    if (
        cfg.check_ma50_breakdown
        and curr_ma50 is not None
        and prev_ma50 is not None
        and prev_close >= prev_ma50
        and curr_close < curr_ma50
    ):
        triggers.append("ma50_breakdown")

    if not triggers:
        return None

    direction = "下跌" if return_1d < 0 else "上涨"
    parts: list[str] = [f"{sym} 当日{direction} {return_1d * 100:+.2f}%"]
    if (
        "volatility_2sigma" in triggers
        and sigma_multiple is not None
        and daily_vol20_prev is not None
    ):
        parts.append(
            f"超过近 20 日日波动（{daily_vol20_prev * 100:.2f}%）的 {sigma_multiple:.2f} 倍"
        )
    if "volume_spike" in triggers and vol_ratio is not None:
        parts.append(f"成交量达近 20 日均量 {vol_ratio:.2f} 倍")
    if "ma20_breakdown" in triggers and curr_ma20 is not None:
        parts.append(f"向下跌破 MA20（{curr_ma20:.2f}）")
    if "ma50_breakdown" in triggers and curr_ma50 is not None:
        parts.append(f"向下跌破 MA50（{curr_ma50:.2f}）")

    trigger_short = " + ".join(TRIGGER_LABELS.get(t, t) for t in triggers)
    occurred = _market_close_iso(day)
    detected = detected_at or datetime.now(SHANGHAI).isoformat(timespec="seconds")
    # 保证 detected_at >= occurred_at（满足前端回放校验 parseReplay 的时间单调要求）
    if datetime.fromisoformat(detected) < datetime.fromisoformat(occurred):
        detected = (
            datetime.fromisoformat(occurred) + pd.Timedelta(seconds=15)
        ).isoformat(timespec="seconds")

    raw_data: dict[str, Any] = {
        "trading_day": day.isoformat(),
        "open": _safe_float(df["open"].iloc[-1]),
        "high": _safe_float(df["high"].iloc[-1]),
        "low": _safe_float(df["low"].iloc[-1]),
        "close": round(curr_close, 4),
        "prev_close": round(prev_close, 4),
        "volume": curr_vol,
        "return_1d": round(return_1d, 6),
        "daily_vol20_prev": (
            round(daily_vol20_prev, 6) if daily_vol20_prev is not None else None
        ),
        "sigma_multiple": (
            round(sigma_multiple, 3) if sigma_multiple is not None else None
        ),
        "vol_ratio": round(vol_ratio, 3) if vol_ratio is not None else None,
        "ma20": round(curr_ma20, 4) if curr_ma20 is not None else None,
        "ma50": round(curr_ma50, 4) if curr_ma50 is not None else None,
        "rsi14": _safe_float(feats["rsi14"].iloc[-1]),
        "dd252": _safe_float(feats["dd252"].iloc[-1]),
        "triggers": triggers,
    }

    return Event(
        event_id=deterministic_event_id(day, sym, "anomaly"),
        event_type="price_volume_anomaly",
        symbol=sym,
        related_symbols=[sym],
        title=f"{sym} 触发异动预警：{trigger_short}",
        summary="；".join(parts) + "。",
        occurred_at=occurred,
        detected_at=detected,
        source_name=source_name,
        source_url=source_url or f"https://finance.yahoo.com/quote/{sym}",
        raw_data=raw_data,
    )


def merge_events(events: list[Event]) -> list[Event]:
    """合并同一事件（按 event_id 或 (symbol, trading_day, event_type) 去重），保证幂等一致。"""
    merged: dict[str, Event] = {}
    order: list[str] = []
    aliases: dict[str, str] = {}

    for ev in events:
        trading_day = str(ev.raw_data.get("trading_day") or ev.occurred_at[:10])
        dedup_key = (
            ev.event_id or f"{ev.symbol or 'MACRO'}|{trading_day}|{ev.event_type}"
        )
        if ev.event_type == "news_event":
            keys = article_keys(ev)
            dedup_key = next(
                (aliases[key] for key in keys if key in aliases), dedup_key
            )
            aliases.update(dict.fromkeys(keys, dedup_key))
        if dedup_key not in merged:
            merged[dedup_key] = ev.model_copy(deep=True)
            if ev.event_type == "news_event":
                merged[dedup_key].raw_data.setdefault("merged_count", 1)
                merged[dedup_key].raw_data.setdefault("merged_ids", [ev.event_id])
            order.append(dedup_key)
            continue

        existing = merged[dedup_key]
        if existing.event_type == "news_event":
            existing.raw_data["merged_ids"] = list(
                dict.fromkeys(
                    [
                        *existing.raw_data["merged_ids"],
                        *ev.raw_data.get("merged_ids", [ev.event_id]),
                    ]
                )
            )
            existing.raw_data["merged_count"] = len(existing.raw_data["merged_ids"])
            if ev.symbol and ev.symbol not in existing.related_symbols:
                existing.related_symbols.append(ev.symbol)
            if ev.raw_data.get("news_severity") == "HIGH":
                existing.raw_data["news_severity"] = "HIGH"
        # 合并 triggers 与 related_symbols（保序去重）
        old_triggers = list(existing.raw_data.get("triggers") or [])
        new_triggers = list(ev.raw_data.get("triggers") or [])
        combined_triggers = list(dict.fromkeys([*old_triggers, *new_triggers]))
        if combined_triggers:
            existing.raw_data["triggers"] = combined_triggers

        existing.related_symbols = list(
            dict.fromkeys([*existing.related_symbols, *ev.related_symbols])
        )
        # 保留较早的发生时间和发现时间，保证多次重复跑输出稳定
        if ev.occurred_at < existing.occurred_at:
            existing.occurred_at = ev.occurred_at
        if ev.detected_at < existing.detected_at:
            existing.detected_at = ev.detected_at

    return [merged[k] for k in order]


def detect_anomalies_batch(
    frames: dict[str, pd.DataFrame],
    *,
    target_day: date | None = None,
    detected_at: str | None = None,
    config: DetectorConfig | None = None,
    source_name: str = "Yahoo Finance",
) -> list[Event]:
    """批量对多只股票执行异动检测并合并去重。"""
    raw_events: list[Event] = []
    for sym, df in frames.items():
        ev = detect_symbol_anomaly(
            sym,
            df,
            target_day=target_day,
            detected_at=detected_at,
            config=config,
            source_name=source_name,
        )
        if ev is not None:
            raw_events.append(ev)
    return merge_events(raw_events)


# ───────────────────────── 数据加载（本地历史数据包 / 实时 Yahoo） ─────────────────────────
def load_bars_from_dir(
    data_dir: Path, symbols: list[str] | None = None
) -> dict[str, pd.DataFrame]:
    """从本地目录读取固定历史行情数据包（支持 <SYMBOL>.csv 或 <SYMBOL>.json）。

    供「CPI 之夜」回放和 4 号 20~30 个历史样本离线确定性评测使用。
    """
    if not data_dir.is_dir():
        raise FileNotFoundError(f"历史数据包目录不存在: {data_dir}")

    wanted = {s.strip().upper() for s in symbols} if symbols else None
    frames: dict[str, pd.DataFrame] = {}

    for path in sorted(data_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in (".csv", ".json"):
            continue
        sym = path.stem.strip().upper()
        if wanted is not None and sym not in wanted:
            continue

        if suffix == ".csv":
            raw_df = pd.read_csv(path)
            records = raw_df.to_dict(orient="records")
        else:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "bars" in loaded:
                records = loaded["bars"]
            elif isinstance(loaded, list):
                records = loaded
            else:
                continue

        normalized: list[dict[str, Any]] = []
        for row in records:
            d_raw = row.get("date") or row.get("Date")
            if d_raw is None:
                continue
            d_val = (
                d_raw
                if isinstance(d_raw, date) and not isinstance(d_raw, datetime)
                else date.fromisoformat(str(d_raw)[:10])
            )
            normalized.append(
                {
                    "date": d_val,
                    "open": row.get("open", row.get("Open")),
                    "high": row.get("high", row.get("High")),
                    "low": row.get("low", row.get("Low")),
                    "close": row.get("close", row.get("Close")),
                    "volume": row.get("volume", row.get("Volume")),
                }
            )

        frame = bars_to_frame(normalized)
        if not frame.empty:
            frames[sym] = frame

    return frames


async def fetch_and_detect(
    symbols: list[str],
    *,
    now_utc: datetime | None = None,
    lookback_days: int = 120,
    target_day: date | None = None,
    config: DetectorConfig | None = None,
    fetch: Fetcher = fetch_daily_bars,
) -> tuple[list[Event], list[str], dict[str, pd.DataFrame]]:
    """实时拉取行情（自动丢弃未收盘 bar）并执行异动检测。"""
    now = now_utc or datetime.now(timezone.utc)
    frames, failed = await collect(symbols, now, lookback_days, fetch)
    detected_at = (
        (now_utc or datetime.now(timezone.utc))
        .astimezone(SHANGHAI)
        .isoformat(timespec="seconds")
    )
    events = detect_anomalies_batch(
        frames,
        target_day=target_day,
        detected_at=detected_at,
        config=config,
        source_name="Yahoo Finance",
    )
    return events, failed, frames
