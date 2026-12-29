"""Loads the fixed stock universes from config/screener.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "screener.yaml"


@dataclass(frozen=True)
class Stock:
    symbol: str
    name: str
    sector: str
    market: str


@dataclass(frozen=True)
class UniverseConfig:
    stocks: tuple[Stock, ...]
    names: dict[str, str]  # market -> display name of its universe
    sector_aliases: dict[str, tuple[str, ...]]

    @property
    def sectors(self) -> list[str]:
        return list(dict.fromkeys(s.sector for s in self.stocks))


@lru_cache(maxsize=1)
def load_universe() -> UniverseConfig:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    stocks: list[Stock] = []
    names: dict[str, str] = {}
    for u in raw["universes"].values():
        names[u["market"]] = u["name"]
        stocks += [Stock(str(s), str(n), sec, u["market"]) for s, n, sec in u["stocks"]]
    aliases = {str(k): tuple(v) for k, v in (raw.get("sector_aliases") or {}).items()}
    return UniverseConfig(tuple(stocks), names, aliases)


def select_stocks(
    market: str = "US",
    sectors: list[str] | None = None,
    exclude: list[str] | None = None,
) -> list[Stock]:
    return [
        s
        for s in load_universe().stocks
        if market in ("ALL", s.market)
        and (not sectors or s.sector in sectors)
        and s.symbol not in (exclude or [])
    ]
