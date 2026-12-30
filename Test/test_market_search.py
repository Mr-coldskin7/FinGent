"""Browsing and searching stocks: parsing, ranking, paging, and failures. No network."""

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api_auth
from Data import stock_search
from Data.providers import stock_pages, yahoo_us
from Data.providers.stock_pages import PAGE_SIZE, SourceError
from routers import market


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    """Fresh caches, and any call a test did not plan for fails loudly."""
    monkeypatch.setattr(market, "_pages", market.Cache(300))
    monkeypatch.setattr(market, "_counts", market.Cache(3))
    monkeypatch.setattr(market, "_searches", market.Cache(300))
    monkeypatch.setattr(market, "_locks", {})
    monkeypatch.setattr(market, "_outbound", asyncio.Semaphore(4))

    async def offline(*_a, **_k):
        raise AssertionError("network call in a test")

    monkeypatch.setattr(stock_pages, "_get_text", offline)
    monkeypatch.setattr(yahoo_us, "fetch_us_quotes", offline)


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(market.router)
    return TestClient(app)


def quote(symbol, market_="us", price=10.0):
    return stock_pages._row(market_, symbol, symbol, "", price, change=1, percent=2)


def stub(monkeypatch, name, result):
    """Replace a source function; an exception is raised, a function is called. Returns the calls."""
    calls = []

    async def fake(*args, **_kwargs):
        calls.append(args)
        if isinstance(result, Exception):
            raise result
        return result(*args) if callable(result) else result

    monkeypatch.setattr(stock_pages, name, fake)
    return calls


def priced(symbols):
    return {s: quote(s) for s in symbols}


DOWN = SourceError("HTTP 456")


# ── ranking ──────────────────────────────────────────────────────────
def symbols(query, limit=20, suggested=()):
    return [s.symbol for s in stock_search.search(query, limit, suggested)]


@pytest.mark.parametrize(
    "query, first",
    [
        ("NVDA", "NVDA"),
        ("nvda", "NVDA"),
        ("英伟达", "NVDA"),
        ("台积电", "TSM"),
        ("谷歌", "GOOGL"),
        ("BRK.B", "BRK-B"),
        ("coca-cola", "KO"),
        ("apple", "AAPL"),
        ("贵州茅台", "sh600519"),
        ("茅台", "sh600519"),
        ("600519", "sh600519"),
        ("600519.SS", "sh600519"),
        ("sz000001", "sz000001"),
        ("６００５１９", "sh600519"),
        ("万 科 A", "sz000002"),
        ("700", "0700.HK"),
        ("00700", "0700.HK"),
        ("0700.hk", "0700.HK"),
        ("腾讯", "0700.HK"),
        ("tencent", "0700.HK"),
        ("恒生指数", "^HSI"),
    ],
)
def test_search_finds_the_obvious_stock_first(query, first):
    assert symbols(query)[0] == first


def test_order_is_code_then_prefix_then_name_then_substring(monkeypatch):
    made = [
        stock_search.make_stock("us", "XABC", "Holding of ABC", size=0),
        stock_search.make_stock("us", "Q", "ABC Company", size=1),
        stock_search.make_stock("us", "ABCD", "Small", size=9),
        stock_search.make_stock("us", "ABCE", "Large", size=2),
        stock_search.make_stock("us", "ABC", "Exact", size=99),
        stock_search.make_stock("us", "ZZZ", "Other", size=0),
    ]
    monkeypatch.setattr(stock_search, "stocks", lambda: {s.symbol: s for s in made})
    assert symbols("abc") == ["ABC", "ABCE", "ABCD", "Q", "XABC"]
    assert symbols("abc", limit=2) == ["ABC", "ABCE"]


def test_one_search_covers_all_markets():
    found = {s.market for s in stock_search.search("中国", 500)}
    assert {"zh", "hk"} <= found
    assert symbols("阿里巴巴")[:2] in (["BABA", "9988.HK"], ["9988.HK", "BABA"])


def test_suggestions_add_new_listings_and_pinyin_but_not_noise():
    new = [("us", "NEWCO", "全新上市")]
    assert symbols("全新上市", suggested=new) == ["NEWCO"]
    assert symbols("zzgzmt", suggested=[("zh", "sh600519", "贵州茅台")]) == ["sh600519"]
    # A digit query that matches neither code nor name is the lookup guessing
    assert symbols("99999123", suggested=[("zh", "sh600519", "贵州茅台")]) == []


@pytest.mark.parametrize("query", ["", "  ", "...", "没有这只股票啊"])
def test_nothing_matches_nothing(query):
    assert symbols(query) == []


def test_name_list_covers_every_market():
    sizes = {m: stock_search.biggest(m, 1, 1)[1] for m in stock_pages.MARKETS}
    assert sizes["zh"] > 5000 and sizes["us"] > 5000 and sizes["hk"] > 2000


# ── parsing ──────────────────────────────────────────────────────────
def test_suspended_stock_has_no_price():
    row = stock_pages._row("zh", "sz000004", "x", "", "0.000", change=0, percent=0)
    assert row["price"] is None and row["changePercent"] is None


async def test_us_page_is_unwrapped_and_symbols_use_a_dash(monkeypatch):
    item = {
        "symbol": "BRK.B", "cname": "伯克希尔", "name": "Berkshire", "price": "590.88",
        "diff": "1.69", "chg": "0.29", "volume": "2315796", "mktcap": "1254982536316",
    }  # fmt: skip
    body = f"/*x*/\nx({json.dumps({'count': '18583', 'data': [item]})});"
    monkeypatch.setattr(stock_pages, "_get_text", lambda *_a, **_k: _value(body))
    rows, total = await stock_pages.fetch_page("us", 1)
    assert total == 18583
    assert (rows[0]["symbol"], rows[0]["name"], rows[0]["price"]) == (
        "BRK-B",
        "伯克希尔",
        590.88,
    )


async def _value(v):
    return v


@pytest.mark.parametrize("body", ["<html>blocked</html>", "null", '{"a":1}', "[1]"])
@pytest.mark.parametrize("market_", stock_pages.MARKETS)
async def test_a_strange_answer_is_a_failure(monkeypatch, body, market_):
    monkeypatch.setattr(stock_pages, "_get_text", lambda *_a, **_k: _value(body))
    with pytest.raises(SourceError):
        await stock_pages.fetch_page(market_, 1)


async def test_suggest_drops_delisted_indices_and_warrants(monkeypatch):
    rows = [
        "NVDA,41,nvda,nvda,英伟达,,英伟达,99,1,ESG,,,",
        "00700,31,00700,00700,腾讯控股,,腾讯控股,99,1,ESG,,,",
        "40240,31,40240,40240,TENCENT N3006,,x,99,1,,,,",
        "sh600700,11,600700,sh600700,*ST数码,,*ST数码,99,0,,,,",
        "sz399010,11,399010,sz399010,深证700,,深证700,99,1,,,,",
        "sh600519,11,600519,sh600519,贵州茅台,,贵州茅台,99,1,ESG,,,",
    ]
    body = f'var suggestvalue="{";".join(rows)}";'
    monkeypatch.setattr(stock_pages, "_get_text", lambda *_a, **_k: _value(body))
    assert [s for _, s, _ in await stock_pages.suggest("x")] == [
        "NVDA",
        "0700.HK",
        "sh600519",
    ]


async def test_quotes_of_three_markets_in_one_request(monkeypatch):
    def line(code, **at):
        f = ["x"] * 50
        for i, v in at.items():
            f[int(i[1:])] = v
        return f'v_{code}="{"~".join(f)}";'

    urls = []

    def answer(url, *_a, **_k):
        urls.append(url)
        base = {"_1": "名", "_3": "10.5", "_31": "0.5", "_32": "5", "_6": "200"}
        return _value(
            line("usBRK.B", **base, _37="1", _45="3", _46="B")
            + line("hk00700", **base, _37="9", _45="3", _46="T")
            + line("sh600519", **base, _37="2", _45="3")
            + line("sh688981", **base, _37="2", _45="3")
            + 'v_pv_none_match="1";'
        )

    monkeypatch.setattr(stock_pages, "_get_text", answer)
    got = await stock_pages.fetch_quotes(
        ["BRK-B", "0700.HK", "sh600519", "sh688981", "NOPE"]
    )
    assert len(urls) == 1
    assert list(got) == ["BRK-B", "0700.HK", "sh600519", "sh688981"]
    assert got["sh600519"]["volume"] == 20000  # lots of 100
    assert got["sh600519"]["turnover"] == 20000
    assert got["sh688981"]["volume"] == 200  # STAR market: already shares
    assert got["0700.HK"]["volume"] == 200


# ── paging ───────────────────────────────────────────────────────────
def test_pages_until_the_end(client, monkeypatch):
    total = PAGE_SIZE + 5
    rows = [quote(f"sh{600000 + i}", "zh") for i in range(total)]
    calls = stub(
        monkeypatch,
        "fetch_page",
        lambda _m, p: (rows[(p - 1) * PAGE_SIZE : p * PAGE_SIZE], None),
    )
    counts = stub(monkeypatch, "fetch_count", total)

    first = client.get("/api/v1/stocks?market=zh&page=1").json()
    second = client.get("/api/v1/stocks?market=zh&page=2").json()
    assert (len(first["stocks"]), first["hasMore"], first["total"]) == (60, True, total)
    assert (len(second["stocks"]), second["hasMore"]) == (5, False)
    past = client.get("/api/v1/stocks?market=zh&page=3").json()
    assert past["success"] and past["stocks"] == [] and not past["hasMore"]

    client.get("/api/v1/stocks?market=zh&page=1")
    assert len(calls) == 3 and len(counts) == 1  # served from cache


def test_unknown_total_still_pages(client, monkeypatch):
    stub(monkeypatch, "fetch_page", ([quote("sh600000", "zh")] * PAGE_SIZE, None))
    stub(monkeypatch, "fetch_count", DOWN)
    got = client.get("/api/v1/stocks?market=zh").json()
    assert got["total"] is None and got["hasMore"]


def test_hong_kong_goes_on_past_the_count_that_is_too_low(client, monkeypatch):
    full = [quote("0700.HK", "hk")] * PAGE_SIZE
    stub(monkeypatch, "fetch_page", lambda _m, p: (full if p < 4 else [], None))
    stub(monkeypatch, "fetch_count", PAGE_SIZE * 2)
    third = client.get("/api/v1/stocks?market=hk&page=3").json()
    assert third["hasMore"] and third["total"] is None and third["source"] == "sina"
    end = client.get("/api/v1/stocks?market=hk&page=4").json()
    assert end["success"] and end["stocks"] == [] and not end["hasMore"]


def test_hong_kong_shows_indices_on_the_first_page_only(client, monkeypatch):
    stub(monkeypatch, "fetch_page", ([quote("0700.HK", "hk")] * PAGE_SIZE, None))
    stub(monkeypatch, "fetch_count", 200)
    stub(monkeypatch, "fetch_quotes", priced)
    first = client.get("/api/v1/stocks?market=hk&page=1").json()
    assert [r["symbol"] for r in first["indices"]] == ["^HSI", "^HSCE", "HSTECH.HK"]
    assert "indices" not in client.get("/api/v1/stocks?market=hk&page=2").json()


@pytest.mark.parametrize("params", ["market=jp", "page=0", "page=401", "page=x"])
def test_bad_page_requests(client, params):
    assert client.get(f"/api/v1/stocks?{params}").status_code == 422


@pytest.mark.parametrize("broken", [DOWN, ([], 18583)])
def test_live_list_down_uses_our_list_with_other_prices(client, monkeypatch, broken):
    stub(monkeypatch, "fetch_page", broken)
    stub(monkeypatch, "fetch_quotes", priced)
    got = client.get("/api/v1/stocks?market=us&page=2").json()
    assert got["success"] and got["source"] == "tencent"
    assert len(got["stocks"]) == PAGE_SIZE and got["hasMore"]
    assert got["total"] == stock_search.biggest("us", 1, 1)[1]


def test_all_sources_down_is_an_error_then_old_data_is_marked(client, monkeypatch):
    stub(monkeypatch, "fetch_page", DOWN)
    stub(monkeypatch, "fetch_quotes", DOWN)
    got = client.get("/api/v1/stocks?market=us").json()
    assert got == {"success": False, "error": market.SOURCE_DOWN}

    stub(monkeypatch, "fetch_page", ([quote("AAPL")], 1))
    assert not client.get("/api/v1/stocks?market=us").json()["stale"]
    monkeypatch.setattr(market, "PAGE_TTL_S", -1)
    stub(monkeypatch, "fetch_page", DOWN)
    old = client.get("/api/v1/stocks?market=us").json()
    assert old["stale"] and old["stocks"][0]["symbol"] == "AAPL"


async def test_same_page_is_loaded_once_for_many_readers(monkeypatch):
    async def slow(*_a):
        calls.append(1)
        await asyncio.sleep(0.01)
        return [quote("AAPL")], 1

    calls: list[int] = []
    monkeypatch.setattr(stock_pages, "fetch_page", slow)
    await asyncio.gather(*(market.list_stocks("us", 1) for _ in range(5)))
    assert len(calls) == 1


# ── search endpoint ──────────────────────────────────────────────────
def test_search_returns_prices_markets_and_is_capped(client, monkeypatch):
    lookups = stub(monkeypatch, "suggest", [])  # enough local matches: not needed
    asked = stub(monkeypatch, "fetch_quotes", priced)
    got = client.get("/api/v1/stocks/search", params={"q": "中国"}).json()
    assert len(got["stocks"]) == market.SEARCH_LIMIT and got["capped"]
    assert len(asked) == 1 and len(asked[0][0]) == market.SEARCH_LIMIT
    assert all(r["price"] == 10.0 and r["market"] for r in got["stocks"])
    client.get("/api/v1/stocks/search", params={"q": " 中国 "})
    assert len(asked) == 1 and lookups == []  # cached


def test_online_lookup_only_when_our_list_is_unsure(client, monkeypatch):
    stub(monkeypatch, "fetch_quotes", priced)
    lookups = stub(monkeypatch, "suggest", [("us", "NEWCO", "全新上市")])
    assert client.get("/api/v1/stocks/search?q=NVDA").json()["stocks"]
    assert lookups == []
    got = client.get("/api/v1/stocks/search", params={"q": "全新上市"}).json()
    assert [r["symbol"] for r in got["stocks"]] == ["NEWCO"] and len(lookups) == 1


def test_no_match_differs_from_lookup_failure(client, monkeypatch):
    stub(monkeypatch, "suggest", [])
    none = client.get("/api/v1/stocks/search?q=qqzzxx").json()
    assert none["stocks"] == [] and not none["lookupFailed"]

    lookups = stub(monkeypatch, "suggest", DOWN)
    unsure = client.get("/api/v1/stocks/search?q=qqzzxy").json()
    assert unsure["stocks"] == [] and unsure["lookupFailed"]
    client.get("/api/v1/stocks/search?q=qqzzxy")
    assert len(lookups) == 2  # a failure is not remembered


def test_prices_fall_back_to_yahoo_then_say_so(client, monkeypatch):
    stub(monkeypatch, "suggest", [])
    stub(monkeypatch, "fetch_quotes", DOWN)

    async def yahoo(names, **_k):
        return [{"symbol": s, "price": 5.0, "name": "Yahoo name"} for s in names]

    monkeypatch.setattr(yahoo_us, "fetch_us_quotes", yahoo)
    row = client.get("/api/v1/stocks/search?q=600519").json()["stocks"][0]
    assert (row["symbol"], row["price"], row["name"]) == ("sh600519", 5.0, "贵州茅台")

    async def nothing(_names, **_k):
        return []

    monkeypatch.setattr(yahoo_us, "fetch_us_quotes", nothing)
    got = client.get("/api/v1/stocks/search?q=000001").json()
    assert got["quotesFailed"] and got["stocks"][0]["price"] is None


def test_search_limits(client):
    assert client.get("/api/v1/stocks/search?q=" + "a" * 41).status_code == 422
    assert client.get("/api/v1/stocks/search").status_code == 422
    assert client.get("/api/v1/stocks/search?q=%20").json()["stocks"] == []


def test_new_endpoints_need_the_token():
    for path in ("/api/v1/stocks", "/api/v1/stocks/search"):
        assert not api_auth.is_public("GET", path)
