"""Keyless quote sources for browsing and searching: Sina (ranked pages, name lookup) and Tencent (batch quotes).

Symbols everywhere: A-shares sh600519, US NVDA / BRK-B, Hong Kong 0700.HK.
Every failure raises SourceError, so "the source is down" never looks like "nothing found".
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Iterable, Optional

import httpx

PAGE_SIZE = 60  # the most that all three Sina lists accept
MARKETS = ("zh", "us", "hk")

_SINA = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center."
_SINA_US = "https://stock.finance.sina.com.cn/usstock/api/jsonp.php/x/US_CategoryService.getList"
_SINA_SUGGEST = "https://suggest3.sinajs.cn/suggest/type=11,12,31,41"
_TENCENT = "https://qt.gtimg.cn/q="
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    "Referer": "https://finance.sina.com.cn/",
}
# market -> (page function, count function, node)
_NODES = {
    "zh": ("getHQNodeData", "getHQNodeStockCount", "hs_a"),
    "hk": ("getHKStockData", "getHKStockCount", "qbgg_hk"),
}
_INDEX_CODES = {"^HSI": "hkHSI", "^HSCE": "hkHSCEI", "HSTECH.HK": "hkHSTECH"}
_A_SHARE = re.compile(r"sh6\d{5}|sz[03]0\d{4}|bj(?:[48]\d{5}|92\d{4})")


class SourceError(Exception):
    """The data source failed or answered with something unusable."""


_client: Optional[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = None


def _http() -> httpx.AsyncClient:
    """One client per event loop: reusing connections saves about a second per search."""
    global _client
    loop = asyncio.get_running_loop()
    if _client is None or _client[0] is not loop:
        limits = httpx.Limits(keepalive_expiry=60)
        _client = loop, httpx.AsyncClient(headers=_HEADERS, limits=limits)
    return _client[1]


async def _get_text(url: str, params: Optional[dict] = None, timeout: float = 8) -> str:
    try:
        # httpx limits each read, not the whole request
        async with asyncio.timeout(timeout):
            r = await _http().get(url, params=params, timeout=timeout)
    except (httpx.HTTPError, TimeoutError) as e:
        raise SourceError(f"{type(e).__name__}") from e
    if r.status_code != 200:
        raise SourceError(f"HTTP {r.status_code}")
    return r.content.decode("gbk", errors="replace")


def _num(value: Any) -> float:
    try:
        n = float(value or 0)
    except (TypeError, ValueError):
        return 0.0
    return n if abs(n) < float("inf") else 0.0  # also turns NaN into 0


def hk_symbol(code: str) -> str:
    return f"{int(code):04d}.HK"


def _row(
    market: str, symbol: str, name: str, name_en: str, price: Any, **rest: Any
) -> dict[str, Any]:
    """One quote. A price of 0 means suspended or never traded: no price rather than a wrong one."""
    traded = _num(price) > 0
    return {
        "market": market,
        "symbol": symbol,
        "name": " ".join(name.split()) or symbol,
        "nameEn": " ".join(name_en.split()),
        "price": _num(price) if traded else None,
        "change": _num(rest.get("change")) if traded else None,
        "changePercent": round(_num(rest.get("percent")), 2) if traded else None,
        "volume": int(_num(rest.get("volume"))),
        "turnover": _num(rest.get("turnover")),
        "marketCap": _num(rest.get("cap")),
    }


def _parse_page(market: str, rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        raise SourceError("unexpected answer")
    try:
        if market == "zh":
            return [
                _row(
                    "zh",
                    r["symbol"],
                    r["name"],
                    "",
                    r["trade"],
                    change=r["pricechange"],
                    percent=r["changepercent"],
                    volume=r["volume"],
                    turnover=r["amount"],
                    cap=_num(r.get("mktcap")) * 1e4,
                )
                for r in rows
            ]
        if market == "hk":
            return [
                _row(
                    "hk",
                    hk_symbol(r["symbol"]),
                    r["name"],
                    r.get("engname") or "",
                    r["lasttrade"],
                    change=r["pricechange"],
                    percent=r["changepercent"],
                    volume=r["volume"],
                    turnover=r["amount"],
                )
                for r in rows
            ]
        return [
            _row(
                "us",
                r["symbol"].replace(".", "-"),
                r.get("cname") or r["name"],
                r["name"],
                r["price"],
                change=r["diff"],
                percent=r["chg"],
                volume=r["volume"],
                cap=r["mktcap"],
            )
            for r in rows
        ]
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise SourceError("unexpected answer") from e


async def fetch_page(
    market: str, page: int, sort: Optional[str] = None
) -> tuple[list[dict[str, Any]], Optional[int]]:
    """One ranked page and the total. The Hong Kong and A-share total is only known to fetch_count."""
    params = {"page": page, "num": PAGE_SIZE, "asc": 0}
    if market == "us":
        # The US list ignores "amount"; ranking by volume puts penny stocks first
        text = await _get_text(
            _SINA_US, {**params, "sort": sort or "mktcap", "market": "", "id": ""}
        )
        text = text[text.find("x(") + 2 : text.rfind(")")]
    else:
        func, _, node = _NODES[market]
        text = await _get_text(
            _SINA + func, {**params, "sort": sort or "amount", "node": node}
        )
    try:
        data = json.loads(text)
    except ValueError as e:
        raise SourceError("unexpected answer") from e
    if market != "us":
        return _parse_page(market, data), None
    if not isinstance(data, dict):
        raise SourceError("unexpected answer")
    return _parse_page("us", data.get("data")), int(_num(data.get("count"))) or None


async def fetch_count(market: str) -> int:
    """How many stocks Sina lists for A-shares or Hong Kong."""
    _, func, node = _NODES[market]
    m = re.search(r"\d+", await _get_text(_SINA + func, {"node": node}))
    if not m or not int(m[0]):
        raise SourceError("unexpected answer")
    return int(m[0])


async def suggest(query: str) -> list[tuple[str, str, str]]:
    """Sina's own lookup (knows pinyin, nicknames, new listings): (market, symbol, name), best first."""
    text = await _get_text(_SINA_SUGGEST, {"key": query}, timeout=3)
    m = re.search(r'suggestvalue="(.*)"', text, re.S)
    if not m:
        raise SourceError("unexpected answer")
    found = []
    for item in m[1].split(";"):
        f = item.split(",")
        if len(f) < 9 or f[8] == "0":  # 0 = delisted
            continue
        kind, code, full, name = f[1], f[2], f[3], f[4]
        if kind == "41":
            found.append(("us", code.upper().replace(".", "-"), name))
        elif kind == "31" and code.isdigit() and 0 < int(code) < 10000:
            found.append(("hk", hk_symbol(code), name))  # above: warrants and bonds
        elif kind in ("11", "12") and _A_SHARE.fullmatch(full):
            found.append(("zh", full, name))  # the rest are indices
    return found


def _tencent_code(symbol: str) -> str:
    if symbol in _INDEX_CODES:
        return _INDEX_CODES[symbol]
    if symbol.endswith(".HK"):
        return "hk" + symbol[:-3].zfill(5)
    if re.fullmatch(r"(?:sh|sz|bj)\d{6}", symbol):
        return symbol
    return "us" + symbol.replace("-", ".")


def _parse_quote(symbol: str, f: list[str]) -> dict[str, Any]:
    code = _tencent_code(symbol)
    if code[:2] == "us":
        return _row(
            "us", symbol, f[1], f[46], f[3], change=f[31], percent=f[32],
            volume=f[6], turnover=f[37], cap=_num(f[45]) * 1e8,
        )  # fmt: skip
    if code[:2] == "hk":
        index = symbol in _INDEX_CODES
        return _row(
            "hk", symbol, f[1], f[46], f[3], change=f[31], percent=f[32],
            volume=0 if index else f[6], turnover=0 if index else f[37],
        )  # fmt: skip
    # A-shares: turnover in 10k yuan, volume in lots of 100 except on the STAR market
    lot = 1 if symbol.startswith(("sh688", "sh689")) else 100
    return _row(
        "zh", symbol, f[1], "", f[3], change=f[31], percent=f[32],
        volume=_num(f[6]) * lot, turnover=_num(f[37]) * 1e4, cap=_num(f[45]) * 1e8,
    )  # fmt: skip


async def fetch_quotes(symbols: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Quotes for up to PAGE_SIZE symbols of any market in one request; unknown ones are left out."""
    codes = {_tencent_code(s): s for s in list(symbols)[:PAGE_SIZE]}
    if not codes:
        return {}
    text = await _get_text(_TENCENT + ",".join(codes))
    if "v_" not in text:
        raise SourceError("unexpected answer")
    out = {}
    for code, body in re.findall(r'v_([\w.]+)="([^"]*)"', text):
        fields = body.split("~")
        if code in codes and len(fields) > 46:
            out[codes[code]] = _parse_quote(codes[code], fields)
    return out
