"""What a person types ("英伟达", "700", "600519", "nvda") -> the Yahoo symbol and a name."""

from __future__ import annotations

import re
from typing import Optional

from Data.hk_symbols import hk_display_name, resolve_hk
from Data.providers import us_stock, zh_stock
from Data.symbol_alias import alias_symbol

US_ZH_NAMES = {
    "英伟达": "NVDA",
    "苹果": "AAPL",
    "微软": "MSFT",
    "谷歌": "GOOGL",
    "亚马逊": "AMZN",
    "特斯拉": "TSLA",
    "脸书": "META",
    "奈飞": "NFLX",
    "博通": "AVGO",
    "超威": "AMD",
    "英特尔": "INTC",
    "高通": "QCOM",
    "美光": "MU",
    "台积电": "TSM",
    "阿斯麦": "ASML",
    "应用材料": "AMAT",
    "泛林": "LRCX",
    "甲骨文": "ORCL",
    "伯克希尔": "BRK-B",
    "摩根大通": "JPM",
    "高盛": "GS",
    "可口可乐": "KO",
    "拼多多": "PDD",
    "蔚来": "NIO",
}
_US_NAMES = {code: name for name, code in US_ZH_NAMES.items()}
_A_SHARE = re.compile(r"(?:SH|SZ|BJ)?(\d{6})(?:\.(?:SS|SH|SZ|BJ))?")


def _a_share(code: str) -> tuple[str, str]:
    suffix = {"sh": "SS", "sz": "SZ", "bj": "BJ"}[zh_stock.input2code(code)[:2]]
    return f"{code}.{suffix}", zh_stock.input2zh(code).replace(" ", "")


def find_symbol(text: str) -> Optional[tuple[str, str]]:
    """(symbol, name), or None. The name is empty when no list knows it."""
    raw = " ".join((text or "").split())
    if not raw:
        return None
    if alias := alias_symbol(raw):
        return alias, us_stock.input2Name(alias) or ""
    if code := US_ZH_NAMES.get(raw):
        return code, raw
    if m := _A_SHARE.fullmatch(raw.upper()):
        return _a_share(m.group(1))
    if hk := resolve_hk(raw):
        return hk, hk_display_name(hk) or ""
    if re.search(r"[一-鿿]", raw):
        plain = raw.replace(" ", "")
        for code, name in zh_stock.mapping.items():
            if str(name).replace(" ", "") == plain:
                return _a_share(str(code))
        return None
    found = us_stock.input2Symbol(raw)
    return (
        (found, _US_NAMES.get(found) or us_stock.input2Name(found) or "")
        if found
        else None
    )
