import re

import pytest

from Screener.engine import DISCLAIMER
from Screener.picker import fallback_criteria, pick
from Screener.universe import load_universe
from Test.screener.conftest import NOW, FakeFetch, FakeModel


async def test_llm_criteria_drive_the_screen():
    model = FakeModel(
        '好的：\n```json\n{"market":"US","preset":"momentum","sectors":["芯片"],'
        '"filters":{"vol20":{"max":2.0}},"limit":3,"as_of":null}\n```'
    )
    r = await pick(model, "选3只强势的芯片股", fetch=FakeFetch(), now=NOW)
    assert r.criteria_source == "llm" and len(model.prompts) == 1
    assert r.criteria and r.criteria.sectors == ["半导体"]
    assert r.screen and r.symbols == r.screen.symbols and len(r.symbols) == 3
    assert DISCLAIMER in r.answer
    rows = re.findall(r"^\| \d+ \| (\S+) \|", r.answer, re.M)
    assert rows == r.symbols


async def test_invalid_output_gets_one_corrective_retry():
    model = FakeModel(
        '{"preset":"momentum","limit":50}', '{"preset":"momentum","limit":10}'
    )
    r = await pick(model, "选股", fetch=FakeFetch(), now=NOW)
    assert r.criteria_source == "llm_retry"
    assert "limit" in model.prompts[1][-1].content


@pytest.mark.parametrize(
    "replies", [("不会", '{"preset":"x"}'), (RuntimeError("down"),)]
)
async def test_falls_back_to_keywords(replies):
    model = FakeModel(*replies)
    r = await pick(model, "美股里哪些股票风险最高", fetch=FakeFetch(), now=NOW)
    assert r.criteria_source == "fallback" and not model.replies
    assert r.criteria and r.criteria.preset == "high_risk_watch"
    assert r.symbols and "关键词规则" in r.answer


@pytest.mark.parametrize(
    "question,preset,market,limit",
    [
        ("帮我选几只股票", "balanced", "US", 5),
        ("低风险的港股选三只", "low_volatility", "HK", 3),
        ("美股里哪些波动最低", "low_volatility", "US", 5),
        ("近3个月超跌的股票", "oversold", "US", 5),
        ("港股和美股里趋势最强的前8", "momentum", "ALL", 8),
        ("选20只上升趋势里回调的", "pullback_in_uptrend", "US", 10),
    ],
)
def test_keyword_rules(question, preset, market, limit):
    c = fallback_criteria(question)
    assert (c.preset, c.market, c.limit) == (preset, market, limit)


async def test_unsupported_conditions_are_disclosed_and_quoted_from_question():
    model = FakeModel('{"preset":"balanced","unsupported":["市盈率","买入 FAKE"]}')
    r = await pick(model, "选市盈率低的股票", fetch=FakeFetch(), now=NOW)
    assert r.unsupported == ["市盈率"]
    assert "未纳入筛选：市盈率" in r.answer and "FAKE" not in r.answer


async def test_a_share_request_is_declined_without_calls():
    model, fetch = FakeModel(), FakeFetch()
    r = await pick(model, "帮我选几只A股", fetch=fetch, now=NOW)
    assert r.criteria_source == "unsupported" and r.symbols == []
    assert not model.prompts and not fetch.calls


async def test_no_data_yields_no_symbols():
    everything = tuple(s.symbol for s in load_universe().stocks)
    r = await pick(None, "选股", fetch=FakeFetch(fail=everything), now=NOW)
    assert r.symbols == [] and "行情数据暂不可用" in r.answer
