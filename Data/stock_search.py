"""Find stocks of all three markets by code or name, best match first. Offline: no network here."""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from Data.hk_symbols import _STOCKS as HK_STOCKS
from Data.hk_symbols import HK_INDEX_NAMES
from Data.symbol_alias import ALIAS_TO_US

NAMES_FILE = Path(__file__).with_name("stock_names.csv")
_US_FILE = Path(__file__).with_name("us_stock_cik_map.csv")
_ZH_FILE = Path(__file__).with_name("zh_stock_map.csv")

# Everyday Chinese names that differ from the listed one
_NICKNAMES = {
    "谷歌": "GOOGL",
    "字母表": "GOOGL",
    "脸书": "META",
    "奈飞": "NFLX",
    "网飞": "NFLX",
    "超威": "AMD",
    "伯克希尔": "BRK-B",
    "台积电": "TSM",
    "阿斯麦": "ASML",
    "泛林": "LRCX",
    "小摩": "JPM",
    "大摩": "MS",
    **ALIAS_TO_US,
}

EXACT_CODE, EXACT_NAME, CODE_PREFIX, NAME_PREFIX, SUBSTRING, SUGGESTED = range(6)


@dataclass(frozen=True)
class Stock:
    market: str
    symbol: str
    name: str
    name_en: str
    codes: tuple[str, ...]  # normalised, every way to type the code
    names: tuple[str, ...]  # normalised
    size: int  # 0 = biggest of its market


def squash(text: str) -> str:
    """Upper case, full width to half width, no spaces or punctuation."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text)).upper()


def make_stock(
    market: str,
    symbol: str,
    name: str,
    name_en: str = "",
    size: int = 10**6,
    extra: Iterable[str] = (),
) -> Stock:
    if market == "zh":
        digits = symbol[2:]
        suffix = {"sh": "SS", "sz": "SZ", "bj": "BJ"}[symbol[:2]]
        codes = [digits, symbol, digits + suffix, digits + symbol[:2]]
    elif market == "hk" and symbol[:-3].isdigit():
        digits = symbol[:-3]
        short, full = digits.lstrip("0"), digits.zfill(5)
        codes = [short, digits, full]
        codes += [c + "HK" for c in codes] + ["HK" + c for c in codes]
    else:
        codes = [symbol]
    # "The Coca-Cola Company" is also typed without "The"
    plain = [re.sub(r"^the\s+", "", n, flags=re.I) for n in (name, name_en)]
    names = dict.fromkeys(squash(n) for n in (name, name_en, *plain, *extra))
    return Stock(
        market=market,
        symbol=symbol,
        name=" ".join(unicodedata.normalize("NFKC", name).split()) or symbol,
        name_en=name_en,
        codes=tuple(squash(c) for c in codes),
        names=tuple(n for n in names if n),
        size=size,
    )


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def stocks() -> dict[str, Stock]:
    """Every known stock by symbol; stock_names.csv first, then what only the older lists have."""
    nicknames: dict[str, list[str]] = {}
    for name, symbol in _NICKNAMES.items():
        nicknames.setdefault(symbol, []).append(name)
    for symbol, (_, aliases) in HK_STOCKS.items():
        nicknames[symbol] = list(aliases)

    out: dict[str, Stock] = {}
    sizes: dict[str, int] = {}

    def add(market: str, symbol: str, name: str, name_en: str = "") -> None:
        if symbol in out:
            return
        size = sizes[market] = sizes.get(market, -1) + 1
        out[symbol] = make_stock(
            market, symbol, name, name_en, size, nicknames.get(symbol, ())
        )

    for symbol, name in HK_INDEX_NAMES.items():
        add("hk", symbol, name)
    for r in _read(NAMES_FILE):
        add(r["market"], r["symbol"], r["name"], r["name_en"])
    for r in _read(_ZH_FILE):
        code = r["code"].strip().zfill(6)
        prefix = "sh" if code[0] == "6" else "bj" if code[0] in "489" else "sz"
        add("zh", prefix + code, r["name"])
    for r in _read(_US_FILE):
        add("us", r["ticker"].strip().upper(), r["name"], r["name"])
    for symbol, (name, _) in HK_STOCKS.items():
        add("hk", symbol, name)
    return out


def biggest(market: str, page: int, page_size: int) -> tuple[list[Stock], int]:
    """A page of stock_names.csv in its own order, and how many it has: used when no live list answers."""
    rows = _ranked().get(market, [])
    return rows[(page - 1) * page_size : page * page_size], len(rows)


@lru_cache(maxsize=1)
def _ranked() -> dict[str, list[Stock]]:
    known, out = stocks(), {}
    for r in _read(NAMES_FILE):
        out.setdefault(r["market"], []).append(known[r["symbol"]])
    return out


def grade(query: str, stock: Stock) -> Optional[int]:
    """How well an already squashed query fits, 0 = best, None = not at all."""
    if query in stock.codes:
        return EXACT_CODE
    if query in stock.names:
        return EXACT_NAME
    if any(c.startswith(query) for c in stock.codes):
        return CODE_PREFIX
    if any(n.startswith(query) for n in stock.names):
        return NAME_PREFIX
    if any(query in n for n in stock.names):
        return SUBSTRING
    return None


def search(
    query: str, limit: int, suggested: Iterable[tuple[str, str, str]] = ()
) -> list[Stock]:
    """Best matches first, bigger companies first among equals.

    `suggested` are (market, symbol, name) rows from an online lookup. They add new listings,
    and pinyin matches that no local rule can explain go last.
    """
    key = squash(query)
    if not key:
        return []
    known = stocks()
    ranked: dict[str, tuple[int, int, Stock]] = {}
    for stock in known.values():
        if (g := grade(key, stock)) is not None:
            ranked[stock.symbol] = (g, stock.size, stock)
    pinyin = key.isascii() and key.isalpha() and len(key) > 1
    for i, (market, symbol, name) in enumerate(suggested):
        row = make_stock(market, symbol, name)
        g = grade(key, row)
        if g is None and pinyin:
            g = SUGGESTED
        if g is None or (symbol in ranked and ranked[symbol][0] <= g):
            continue
        stock = known.get(symbol, row)
        ranked[symbol] = (g, i if g == SUGGESTED else stock.size, stock)
    best = sorted(ranked.values(), key=lambda r: (r[0], r[1], r[2].symbol))
    return [stock for _, _, stock in best[:limit]]
