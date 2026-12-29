"""港股：代码归一、服务路由、结果验证基准、工具输出、行情接口。全部用假数据源，不走网络。"""

import asyncio
import json
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import api_server
from Data import outcome as O
from Data.hk_symbols import BARE_NAMES, HK_MARKET_SYMBOLS, MARKED_ONLY, resolve_hk
from Data.models import BasicInfo, DataType
from Data.providers import hk_stock, us_stock, yahoo_us, zh_stock
from Data.service import InfoService
from LLM import risk_tools
from LLM import unified_stock_tools as tools


# ---------- 代码归一 ----------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("700", "0700.HK"),
        ("0700.HK", "0700.HK"),
        ("0700.hk", "0700.HK"),
        ("00700", "0700.HK"),
        ("00700.HK", "0700.HK"),
        ("HK00700", "0700.HK"),
        ("5", "0005.HK"),
        ("80700.HK", "80700.HK"),
        ("腾讯控股(00700.HK)", "0700.HK"),
        ("港股 700", "0700.HK"),
        ("腾讯", "0700.HK"),
        ("Tencent", "0700.HK"),
        ("Tencent HK", "0700.HK"),
        ("阿里巴巴 HK", "9988.HK"),
        ("美团", "3690.HK"),
        ("美团-W", "3690.HK"),
        ("汇丰", "0005.HK"),
        ("港交所", "0388.HK"),
        ("小米", "1810.HK"),
        ("比亚迪股份", "1211.HK"),
        ("恒生指数", "^HSI"),
        ("恒指", "^HSI"),
        ("hsi", "^HSI"),
        ("^HSI", "^HSI"),
        ("恒生科技指数", "HSTECH.HK"),
        ("^HSTECH", "HSTECH.HK"),
        ("国企指数", "^HSCE"),
        # 两地上市：带港股标记才走港股
        ("比亚迪 港股", "1211.HK"),
        ("比亚迪HK", "1211.HK"),
        ("港股比亚迪", "1211.HK"),
        ("中国移动H股", "0941.HK"),
        ("HSBC HK", "0005.HK"),
        # 不属于港股
        ("比亚迪", None),
        ("中国移动", None),
        ("HSBC", None),
        ("BABA", None),
        ("600519", None),
        ("000700", None),
        ("000700.HK", None),
        ("sh600519", None),
        ("AAPL", None),
        ("HKIT", None),
        ("000660", None),
        ("海力士", None),
        ("0", None),
        ("", None),
    ],
)
def test_resolve_hk(text, expected):
    assert resolve_hk(text) == expected


def test_bare_names_never_shadow_existing_listings():
    """不带港股标记的名称，不能与 A 股名称或美股映射表里已有的代码/名称冲突。"""
    us = us_stock.pd.read_csv("Data/us_stock_cik_map.csv", dtype=str)
    known = set(zh_stock.df["name"]) | set(us["ticker"]) | set(us["name"].str.upper())
    assert not known & set(BARE_NAMES)
    assert not set(MARKED_ONLY) & set(BARE_NAMES)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("00700", ("HK", "0700.HK")),
        ("恒生指数", ("HK", "^HSI")),
        ("比亚迪", ("CN", "002594")),
        ("比亚迪 港股", ("HK", "1211.HK")),
        ("600519", ("CN", "600519")),
        ("sh600519", ("CN", "600519")),
        ("海力士", ("US", "SKHY")),
        ("AAPL", ("US", "AAPL")),
    ],
)
def test_service_resolve(text, expected):
    assert object.__new__(InfoService)._resolve(text) == expected


def test_unknown_hk_name_gives_clear_error():
    with pytest.raises(ValueError, match="港股代码"):
        object.__new__(InfoService)._resolve("不存在公司 港股")


# ---------- 服务与工具 ----------
def _bar(d: date, close: float = 101.0) -> dict:
    return {
        "date": d,
        "open": 100.0,
        "close": close,
        "high": 102.0,
        "low": 99.0,
        "volume": None,
    }


@pytest.fixture
def fake_yahoo(monkeypatch):
    calls: list[str] = []

    async def bars(symbol, start, end, timeout=15.0):
        calls.append(symbol)
        # 区间外多给一根：必须被过滤掉
        return [_bar(end - timedelta(days=i)) for i in (2, 1, 0)] + [
            _bar(end + timedelta(days=1), 999.0)
        ]

    async def info(symbol):
        return BasicInfo(symbol, "腾讯控股", "HKD", "HKEX", "香港交易所", "HK")

    async def no_sleep(_):
        return None

    monkeypatch.setattr(yahoo_us, "fetch_daily_bars", bars)
    monkeypatch.setattr(hk_stock, "get_basic_info", info)
    monkeypatch.setattr(tools.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(tools, "_stock_service", InfoService(cache_ttl=1))
    return calls


def test_service_routes_hk(fake_yahoo):
    data = asyncio.run(
        InfoService().fetch(
            "700",
            [DataType.PRICE_DATA, DataType.BASIC_INFO, DataType.FINANCIAL_REPORT],
            use_cache=False,
            start_date="2026-12-01",
            end_date="2026-12-10",
        )
    )
    assert (data.market_type, data.symbol) == ("HK", "0700.HK")
    assert fake_yahoo == ["0700.HK"]
    assert [p.date for p in data.price_data] == [
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
    ]
    assert data.price_data[0].volume == 0
    assert data.basic_info and data.basic_info.currency == "HKD"
    price, info, report = data.data_sources
    assert price.success and info.success and not report.success
    assert "港股暂不支持" in (report.error_msg or "")


def test_no_data_is_reported_not_invented(monkeypatch):
    async def empty(*a, **k):
        return []

    monkeypatch.setattr(yahoo_us, "fetch_daily_bars", empty)
    data = asyncio.run(
        InfoService().fetch("4999.HK", [DataType.PRICE_DATA], use_cache=False)
    )
    assert data.price_data == [] and not data.data_sources[0].success


def test_price_tool_for_index(fake_yahoo):
    out = json.loads(asyncio.run(tools.get_stock_price.ainvoke({"symbol": "恒生指数"})))
    assert (out["symbol"], out["market_type"], out["currency"]) == ("^HSI", "HK", "HKD")
    assert len(out["data"]) == 3 and "3 个交易日" in out["note"]


@pytest.mark.parametrize(
    "tool",
    [
        tools.get_stock_company_info,
        tools.get_stock_financial_report_links,
        tools.get_stock_financial_statements,
        tools.get_full_stock_analysis,
    ],
)
def test_fundamental_tools_say_unsupported(fake_yahoo, tool):
    out = asyncio.run(tool.ainvoke({"symbol": "0700.HK"}))
    assert json.loads(out)["market_type"] == "HK" and "港股暂不支持" in out


def test_risk_tools_use_hsi_benchmark(monkeypatch):
    seen = []

    async def fetch(symbol, lookback_days=252):
        seen.append(symbol)
        raise ValueError("stop")

    monkeypatch.setattr(risk_tools, "_fetch_price_data", fetch)
    market = risk_tools._resolve_market("0700.HK")
    asyncio.run(risk_tools._fetch_benchmark_returns(market))
    assert market == "HK" and seen == ["^HSI"]


# ---------- 结果验证 ----------
def test_outcome_symbol_and_benchmark():
    assert O.yahoo_symbol("00700") == "0700.HK"
    assert O.yahoo_symbol("恒生指数") == "^HSI"
    assert O.benchmark_for("0700.HK") == "^HSI"
    assert O.benchmark_for("9988.hk") == "^HSI"
    assert O.benchmark_for("比亚迪 港股") == "^HSI"


def test_index_is_not_scored_against_itself():
    class Memory:
        saved: list = []
        bumped: list = []

        async def pending_verifications(self, h, min_age_days, limit):
            row = {
                "created_at": "2026-10-05 02:00:00",
                "stock_symbol": "^HSI",
                "votes": {"a": "HOLD"},
            }
            return [{"id": 1, **row}]

        async def bump_verify_attempts(self, rid):
            self.bumped.append(rid)

        async def save_outcome_rows(self, *a, **k):
            self.saved.append(a)

    async def fetch(sym, start, end):
        return [_bar(start + timedelta(days=i)) for i in range((end - start).days)]

    mm = Memory()
    summary = asyncio.run(
        O.verify_pending(
            mm,  # pyright: ignore[reportArgumentType]  # minimal stand-in for MemoryManager
            horizons=(5,),
            fetch=fetch,
        )
    )
    assert summary["pending"] == 1 and mm.saved == [] and mm.bumped == [1]


# ---------- 行情 ----------
def test_quote_with_only_todays_bar_uses_reported_change():
    ts = int(datetime(2026, 12, 29, 8, tzinfo=timezone.utc).timestamp())
    result = {
        "meta": {
            "regularMarketPrice": 3512.56,
            "regularMarketChangePercent": 0.482,
            "regularMarketTime": ts,
            "gmtoffset": 28800,
        },
        "timestamp": [ts],
        "indicators": {"quote": [{"close": [3512.56]}]},
    }
    q = yahoo_us.parse_chart("HSTECH.HK", {"chart": {"result": [result]}})
    assert q and q["changePercent"] == 0.48 and q["change"] == pytest.approx(16.85)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_server, "_MARKET_CACHE", {})
    monkeypatch.setattr(api_server, "_MARKET_LOCKS", {})
    monkeypatch.setattr(api_server, "_save_market_snapshot", lambda *a: None)
    return TestClient(api_server.app, client=("127.0.0.1", 50000))


def test_market_endpoint_hk(client, monkeypatch):
    calls = []

    async def quotes(symbols, days=7, timeout=10.0):
        calls.append(list(symbols))
        pct = {"^HSI": 0.1, "0700.HK": -1.0, "9988.HK": 3.0}
        return [
            {"symbol": s, "name": "EN", "price": 1.0, "changePercent": pct[s]}
            for s in symbols
            if s in pct
        ]

    monkeypatch.setattr(yahoo_us, "fetch_us_quotes", quotes)
    body = client.get("/api/v1/market?market=hk").json()
    assert body["success"] and body["market"] == "hk" and body["source"] == "yahoo"
    assert [s["symbol"] for s in body["stocks"]] == ["^HSI", "9988.HK", "0700.HK"]
    assert body["stocks"][0]["name"] == "恒生指数"
    assert "HSTECH.HK" in body["missing"]
    assert client.get("/api/v1/market?market=hk").json()["cached"] is True
    assert calls == [list(HK_MARKET_SYMBOLS)]


def test_market_endpoint_hk_failure_is_an_error(client, monkeypatch):
    async def none(*a, **k):
        return []

    monkeypatch.setattr(yahoo_us, "fetch_us_quotes", none)
    body = client.get("/api/v1/market?market=hk").json()
    assert body["success"] is False and "港股" in body["error"]
