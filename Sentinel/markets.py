"""Keyless market monitors. Prices are completed five-minute bars, not tick data.

Kraken spot pairs use real USD, independent of any USDT peg. Binance rates are
absolute per funding period (not annualized). Only anomalous observations produce
events; normal quotes remain available on the cycle report.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx

from Sentinel.schemas import Event

SPOT = {
    "BTC-USD": "XBTUSD",
    "ETH-USD": "ETHUSD",
    "USDT-USD": "USDTUSD",
    "USDC-USD": "USDCUSD",
}
FUTURES = {"BTC-USD": "BTCUSDT", "ETH-USD": "ETHUSDT"}
STABLE = {"USDC-USD", "USDT-USD"}
BAR = timedelta(minutes=5)
# Covers the default 15-minute poll and the preceding bar for overlap.
WINDOW = timedelta(minutes=20)
MOVE_LIMIT = 0.02
PEG_LIMIT = 0.005
FUNDING_LIMIT = 0.001
MarketFetcher = Callable[[str], Awaitable[dict[str, Any]]]


def is_crypto(symbol: str) -> bool:
    """Bare BTC and ETH are also US ETF tickers. Use -USD for spot assets."""
    s = symbol.strip().upper()
    return f"{s}-USD" in STABLE or bool(
        re.fullmatch(r"[A-Z0-9]+[-/](?:USD|USDT|USDC)", s)
    )


def region_for(symbol: str | None) -> str:
    s = (symbol or "").strip().upper()
    if not s or s == "MACRO":
        return "MACRO"
    if is_crypto(s):
        return "CRYPTO"
    if (
        s.endswith(".HK")
        or s in {"^HSI", "^HSCE"}
        or re.fullmatch(r"(?:HK)?\d{1,5}", s)
    ):
        return "HK"
    if s.endswith((".SH", ".SS", ".SZ", ".BJ")) or re.fullmatch(
        r"(?:SH|SZ|BJ)?\d{6}", s
    ):
        return "CN"
    return "US"


def _ticker(symbol: str) -> str:
    if m := re.fullmatch(r"(SH|SZ|BJ)(\d{6})", symbol):
        exchange = "SS" if m[1] == "SH" else m[1]
        return f"{m[2]}.{exchange}"
    if m := re.fullmatch(r"(?:HK)?(\d{1,5})(?:\.HK)?", symbol):
        return f"{int(m[1]):04d}.HK"
    if re.fullmatch(r"\d{6}", symbol):
        if symbol.startswith(("4", "8", "92")):
            return symbol + ".BJ"
        return symbol + (".SS" if symbol.startswith("6") else ".SZ")
    return symbol.removesuffix(".SH") + ".SS" if symbol.endswith(".SH") else symbol


def _number(v: Any, *, price: bool = True) -> float:
    value = float(v)
    if not math.isfinite(value) or (price and value <= 0):
        raise ValueError("invalid quote")
    return value


def _ohlc(payload: dict, crypto: bool) -> list[tuple[int, float, float]]:
    """Return start seconds, open and close. Kraken always includes an unfinished last bar."""
    if crypto:
        if payload.get("error"):
            raise ValueError("Kraken error")
        result = payload["result"]
        (bars,) = [v for k, v in result.items() if k != "last"]
        rows = [(r[0], r[1], r[4]) for r in bars[:-1]]
    else:
        result = payload["chart"]["result"][0]
        prices = result["indicators"]["quote"][0]
        rows = list(
            zip(result["timestamp"], prices["open"], prices["close"], strict=True)
        )
    out = [
        (int(ts), _number(o), _number(c))
        for ts, o, c in rows
        if o is not None and c is not None
    ]
    if not out:
        raise ValueError("missing prices")
    return sorted(out)


def _price_signals(
    symbol: str, source: str, url: str, payload: dict, now: datetime, day: date | None
) -> tuple[list[Event], dict]:
    region = region_for(symbol)
    crypto = region == "CRYPTO"
    zone = {
        "US": "America/New_York",
        "CN": "Asia/Shanghai",
        "HK": "Asia/Hong_Kong",
    }.get(region, "UTC")
    tz = ZoneInfo(zone)
    latest: dict = {}
    events = []
    for start, opening, closing in _ohlc(payload, crypto):
        end = datetime.fromtimestamp(start, timezone.utc) + BAR
        local_day = (end - BAR).astimezone(tz).date()
        if end > now or (day is not None and day != local_day):
            continue
        if now - end >= WINDOW:
            continue
        change = closing / opening - 1
        latest = dict(
            symbol=symbol,
            region=region,
            price=closing,
            observed_at=end.isoformat(),
            source_id=source,
            return_5m=change,
        )
        if symbol in STABLE:
            if 1 - PEG_LIMIT <= closing <= 1 + PEG_LIMIT:
                continue
            trigger = "stablecoin_depeg"
            # A persistent deviation should not notify at each poll.
            key = f"{local_day}_{'below' if closing < 1 else 'above'}"
            reason = f"美元价格 {closing:.6f}，偏离 1 美元 {closing - 1:+.3%}，超过 {PEG_LIMIT:.1%}"
        else:
            if 1 - MOVE_LIMIT <= closing / opening <= 1 + MOVE_LIMIT:
                continue
            trigger = "intraday_move"
            key = str(start)
            reason = f"5 分钟涨跌幅 {change:+.2%}，绝对值超过 {MOVE_LIMIT:.1%}"
        events.append(
            Event(
                event_id=f"evt_{symbol}_{trigger}_{key}",
                event_type="crypto_event" if crypto else "price_volume_anomaly",
                symbol=symbol,
                related_symbols=[symbol],
                occurred_at=end.isoformat(),
                detected_at=now.isoformat(),
                title=f"{symbol} {'稳定币脱锚' if symbol in STABLE else '盘中价格异动'}",
                summary=reason,
                source_name="Kraken" if crypto else "Yahoo Finance",
                source_url=url,
                raw_data={
                    **latest,
                    "trading_day": local_day.isoformat(),
                    "triggers": [trigger],
                    "interval": "5m",
                    "open": opening,
                    "close": closing,
                    "risk_level": "HIGH" if symbol in STABLE else "MEDIUM",
                },
            )
        )
    if crypto and not latest:
        raise ValueError("no fresh completed bars")
    return events, latest


def _funding_signal(
    symbol: str, source: str, url: str, payload: dict, now: datetime, day: date | None
) -> tuple[list[Event], dict]:
    stamp = datetime.fromtimestamp(int(payload["time"]) / 1000, timezone.utc)
    due = datetime.fromtimestamp(int(payload["nextFundingTime"]) / 1000, timezone.utc)
    rate = _number(payload["lastFundingRate"], price=False)
    if (
        payload["symbol"] != FUTURES[symbol]
        or not (now - WINDOW < stamp <= now < due)
        or (day is not None and day != stamp.date())
    ):
        raise ValueError("invalid funding snapshot")
    fields = dict(
        funding_rate=rate,
        funding_observed_at=stamp.isoformat(),
        next_funding_at=due.isoformat(),
        funding_source_id=source,
    )
    if abs(rate) <= FUNDING_LIMIT:
        return [], fields
    event = Event(
        event_id=f"evt_{symbol}_funding_{int(due.timestamp())}",
        event_type="crypto_event",
        symbol=symbol,
        related_symbols=[symbol],
        title=f"{symbol} 永续合约资金费率异常",
        summary=f"{FUTURES[symbol]} 最新资金费率 {rate:+.4%}，绝对值超过 {FUNDING_LIMIT:.2%}",
        occurred_at=stamp.isoformat(),
        detected_at=now.isoformat(),
        source_name="Binance",
        source_url=url,
        raw_data={
            **fields,
            "source_id": source,
            "region": "CRYPTO",
            "interval": "funding",
            "trading_day": stamp.date().isoformat(),
            "triggers": ["funding_rate_anomaly"],
            "risk_level": "MEDIUM",
        },
    )
    return [event], fields


async def fetch_market_events(
    *,
    symbols: list[str],
    target_day: date | None,
    detected_at: str | None,
    failed_sources: list[dict],
    crypto: bool,
    intraday: bool,
    fetcher: MarketFetcher | None = None,
    quotes: list[dict] | None = None,
) -> list[Event]:
    """A supplied detection time freezes the clock. Otherwise use local receipt time."""
    jobs = []
    if crypto:
        for symbol, pair in SPOT.items():
            jobs.append(
                (
                    symbol,
                    "kraken",
                    f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval=5",
                )
            )
        for symbol, pair in FUTURES.items():
            jobs.append(
                (
                    symbol,
                    "binance",
                    f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={pair}",
                )
            )
    if intraday:
        for symbol in dict.fromkeys(s.strip().upper() for s in symbols):
            if symbol and not is_crypto(symbol):
                ticker = quote(_ticker(symbol), safe="")
                jobs.append(
                    (
                        symbol,
                        "yahoo",
                        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1d&interval=5m",
                    )
                )
    if not jobs:
        return []
    slots = asyncio.Semaphore(4)
    async with httpx.AsyncClient(
        timeout=10, headers={"User-Agent": "Mozilla/5.0"}
    ) as client:

        async def read(symbol: str, provider: str, url: str):
            source = f"{provider}:{symbol}"
            async with slots:
                try:
                    if fetcher:
                        payload = await fetcher(url)
                    else:
                        response = await client.get(url)
                        response.raise_for_status()
                        payload = response.json()
                    if detected_at is not None:
                        now = datetime.fromisoformat(detected_at)
                        if not now.tzinfo:
                            raise ValueError("missing timezone")
                    else:
                        now = datetime.now().astimezone()
                        # Exchange clocks can lead the local clock by a second.
                        # Never admit a future observation or rewrite its timestamp.
                        if provider == "binance":
                            skew = int(payload["time"]) / 1000 - now.timestamp()
                            if 0 < skew <= 3:
                                # Leave a timer tick for coarse event-loop clocks.
                                await asyncio.sleep(skew + 0.05)
                                now = datetime.now().astimezone()
                    parser = (
                        _funding_signal if provider == "binance" else _price_signals
                    )
                    return parser(symbol, source, url, payload, now, target_day)
                except Exception as exc:
                    # Do not include exception messages containing network credentials.
                    error = (
                        f"HTTP {exc.response.status_code}"
                        if isinstance(exc, httpx.HTTPStatusError)
                        else type(exc).__name__
                    )
                    failed_sources.append(
                        {"source_id": source, "status": "failed", "error": error}
                    )
                    return [], {}

        results = await asyncio.gather(*(read(*job) for job in jobs))
    events: dict[str, Event] = {}
    snapshots: dict[str, dict] = {}
    for (symbol, _, _), (signals, fields) in zip(jobs, results, strict=True):
        for e in signals:
            events.setdefault(e.event_id, e)
        if fields:
            snapshots.setdefault(symbol, {}).update(fields)
    if quotes is not None:
        quotes.extend(q for q in snapshots.values() if "price" in q)
    return sorted(events.values(), key=lambda e: e.occurred_at)
