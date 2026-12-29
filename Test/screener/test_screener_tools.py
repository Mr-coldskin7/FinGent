import json

import pytest

from LLM import screener_tools
from LLM.registry import TOOL_CATALOG, all_agents
from LLM.screener_tools import list_stock_universe, screen_stocks
from Screener import engine
from Test.screener.conftest import NOW, FakeFetch


@pytest.fixture
def offline(monkeypatch):
    async def fake_screen(criteria):
        return await engine.screen(criteria, FakeFetch(fail=("NVDA",)), NOW)

    monkeypatch.setattr(screener_tools, "screen", fake_screen)


async def test_screen_stocks_returns_compact_json(offline):
    out = await screen_stocks.ainvoke({"preset": "momentum", "limit": 2})
    data = json.loads(out)
    assert len(data["candidates"]) == 2 and data["missing"] == ["NVDA"]
    assert ": " not in out.split('"reasons"')[0]


@pytest.mark.parametrize(
    "args",
    [
        {"preset": "nope"},
        {"limit": 99},
        {"limit": "many"},
        {"as_of_date": "yesterday"},
        {"filters": {"pe": {"max": 3}}},
        {"sectors": "半导体"},
    ],
)
async def test_bad_arguments_never_raise(offline, args):
    out = await screen_stocks.ainvoke(args)
    assert isinstance(out, str) and "error" in out.lower()


async def test_internal_failure_never_raises(monkeypatch):
    async def boom(criteria):
        raise RuntimeError("boom")

    monkeypatch.setattr(screener_tools, "screen", boom)
    assert "boom" in json.loads(await screen_stocks.ainvoke({}))["error"]


async def test_list_universe():
    data = json.loads(await list_stock_universe.ainvoke({"market": "hk"}))
    assert data["count"] == len(data["stocks"]) > 0
    assert "error" in json.loads(await list_stock_universe.ainvoke({"sector": "x"}))


def test_registered_for_any_role():
    assert {"screen_stocks", "list_stock_universe"} <= set(TOOL_CATALOG)
    names = {t.name for t in all_agents()["stock-screener"].tools}
    assert names == {"screen_stocks", "list_stock_universe", "get_stock_price"}
