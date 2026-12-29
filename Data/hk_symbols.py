"""
Hong Kong symbol handling: the single place that turns codes and names into Yahoo symbols.

- Codes: 700 / 00700 / 0700.HK / HK00700 -> 0700.HK. Six-digit codes are always A-shares.
- Indices: 恒生指数 / HSI -> ^HSI, 恒生科技指数 -> HSTECH.HK, 国企指数 -> ^HSCE.
- Names: a name that already resolves to an A-share or US listing (比亚迪, 中国移动 ...) keeps
  doing so unless the text says 港股 / H股 / HK.
"""

from __future__ import annotations

import re
from typing import Optional

from Data.symbol_alias import alias_symbol

HSI = "^HSI"
HSCEI = "^HSCE"
HSTECH = "HSTECH.HK"  # Yahoo has no data under ^HSTECH

HK_INDEX_NAMES: dict[str, str] = {
    HSI: "恒生指数",
    HSCEI: "国企指数",
    HSTECH: "恒生科技指数",
}

_INDEX_ALIASES: dict[str, str] = {
    **{k: HSI for k in ("恒生指数", "恒生", "恒指", "HSI", "^HSI", "HANGSENGINDEX")},
    **{
        k: HSTECH
        for k in (
            "恒生科技指数",
            "恒生科技",
            "恒科",
            "恒科指数",
            "HSTECH",
            "^HSTECH",
            "HSTECH.HK",
            "HANGSENGTECH",
            "HANGSENGTECHINDEX",
        )
    },
    **{
        k: HSCEI
        for k in (
            "国企指数",
            "恒生国企指数",
            "恒生中国企业指数",
            "H股指数",
            "HSCEI",
            "HSCE",
            "^HSCE",
            "^HSCEI",
        )
    },
}

# code -> (display name, aliases that resolve on their own)
_STOCKS: dict[str, tuple[str, tuple[str, ...]]] = {
    "0700.HK": ("腾讯控股", ("腾讯", "TENCENT")),
    "9988.HK": ("阿里巴巴-W", ("阿里巴巴", "阿里")),
    "3690.HK": ("美团-W", ("美团", "MEITUAN")),
    "0005.HK": ("汇丰控股", ("汇丰", "汇丰银行")),
    "0388.HK": ("香港交易所", ("港交所", "香港交易及结算所", "HKEX")),
    "1810.HK": ("小米集团-W", ("小米", "小米集团", "XIAOMI")),
    "1211.HK": ("比亚迪股份", ()),
    "1299.HK": ("友邦保险", ("友邦",)),
    "0941.HK": ("中国移动", ()),
    "0939.HK": ("建设银行", ()),
    "1398.HK": ("工商银行", ()),
    "3988.HK": ("中国银行", ()),
    "3968.HK": ("招商银行", ()),
    "2318.HK": ("中国平安", ()),
    "2628.HK": ("中国人寿", ()),
    "0883.HK": ("中国海洋石油", ()),
    "0857.HK": ("中国石油股份", ()),
    "0981.HK": ("中芯国际", ()),
    "0992.HK": ("联想集团", ("联想", "LENOVO")),
    "9618.HK": ("京东集团-SW", ("京东", "京东集团")),
    "9999.HK": ("网易-S", ("网易",)),
    "9888.HK": ("百度集团-SW", ("百度", "百度集团")),
    "1024.HK": ("快手-W", ("快手", "KUAISHOU")),
    "9633.HK": ("农夫山泉", ()),
    "9992.HK": ("泡泡玛特", ("POPMART",)),
    "0016.HK": ("新鸿基地产", ("新鸿基",)),
    "0001.HK": ("长和", ("长江和记",)),
    "0027.HK": ("银河娱乐", ()),
    "0669.HK": ("创科实业", ("创科",)),
    "2020.HK": ("安踏体育", ("安踏",)),
    "2015.HK": ("理想汽车-W", ("理想汽车", "理想")),
}

# Already an A-share name or a US ticker: only valid together with an explicit HK marker.
MARKED_ONLY: dict[str, str] = {
    "比亚迪": "1211.HK",
    "BYD": "1211.HK",
    "中国移动": "0941.HK",
    "建设银行": "0939.HK",
    "工商银行": "1398.HK",
    "中国银行": "3988.HK",
    "招商银行": "3968.HK",
    "中国平安": "2318.HK",
    "中国人寿": "2628.HK",
    "中国海油": "0883.HK",
    "中国石油": "0857.HK",
    "中芯国际": "0981.HK",
    "SMIC": "0981.HK",
    "HSBC": "0005.HK",
    "AIA": "1299.HK",
    "ALIBABA": "9988.HK",
    "BABA": "9988.HK",
    "JD": "9618.HK",
    "BAIDU": "9888.HK",
    "BIDU": "9888.HK",
}


def _bare_names() -> dict[str, str]:
    out: dict[str, str] = {}
    for code, (display, aliases) in _STOCKS.items():
        for name in (display, re.sub(r"-S?W?$", "", display), *aliases):
            if name not in MARKED_ONLY:
                out[name] = code
    return out


BARE_NAMES: dict[str, str] = _bare_names()

# Market page: indices first, then major stocks
HK_MARKET_STOCKS: tuple[str, ...] = tuple(list(_STOCKS)[:24])
HK_MARKET_SYMBOLS: tuple[str, ...] = (*HK_INDEX_NAMES, *HK_MARKET_STOCKS)

_CODE_RE = re.compile(r"(?:HK[.:]?)?(\d{1,5})(?:\.HK)?")
_EMBEDDED_CODE_RE = re.compile(r"(?<![\dA-Z])(\d{1,5})\.HK(?![A-Z])")
# "HK" only counts when set apart (腾讯 HK / 腾讯HK / BYD.HK), so tickers like HKIT stay US
_MARKER_RE = re.compile(
    r"港股|[HＨ]股|[(（]HK[)）]|(?:(?<=[一-鿿])|[\s.\-:]+)HK$|^HK(?:[\s.:]+|(?=[一-鿿]))"
)


def _format_code(digits: str) -> Optional[str]:
    number = int(digits)
    return f"{number:04d}.HK" if number else None


def has_hk_marker(text: str) -> bool:
    """True when the text explicitly asks for the Hong Kong listing."""
    return bool(_MARKER_RE.search((text or "").strip().upper()))


def resolve_hk(text: str) -> Optional[str]:
    """Return the Yahoo symbol for a Hong Kong code, index or name, else None."""
    raw = (text or "").strip().upper()
    if not raw or alias_symbol(raw):
        return None

    key = "".join(raw.split())
    if key in _INDEX_ALIASES:
        return _INDEX_ALIASES[key]
    if m := _CODE_RE.fullmatch(key):
        return _format_code(m.group(1))
    embedded = {_format_code(d) for d in _EMBEDDED_CODE_RE.findall(raw)}
    if len(embedded) == 1:  # e.g. 腾讯控股(00700.HK)
        return embedded.pop()
    if key in BARE_NAMES:
        return BARE_NAMES[key]

    if not has_hk_marker(raw):
        return None
    name = "".join(_MARKER_RE.sub(" ", raw).split()).strip("()（）-.:")
    if name in _INDEX_ALIASES:
        return _INDEX_ALIASES[name]
    if m := _CODE_RE.fullmatch(name):
        return _format_code(m.group(1))
    return MARKED_ONLY.get(name) or BARE_NAMES.get(name)


def is_hk_index(symbol: str) -> bool:
    return symbol in HK_INDEX_NAMES


def hk_display_name(symbol: str) -> Optional[str]:
    """Chinese display name for a normalised symbol, if it is one we list."""
    if symbol in HK_INDEX_NAMES:
        return HK_INDEX_NAMES[symbol]
    entry = _STOCKS.get(symbol)
    return entry[0] if entry else None
