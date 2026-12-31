"""What agents can read of the macro page and the news, and what they must not see."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from Data.providers import macro_dashboard
from LLM import macro_tools
from LLM.graph import ask_with_tools
from LLM.registry import all_agents
from RAG.point_in_time import bind_as_of, reset_as_of
from Sentinel import newsroom
from Sentinel.newsroom import Headline, NewsStore


def _indicator(name: str, region: str, points: list[tuple[str, float]]) -> dict:
    return {
        "id": name,
        "name": name,
        "region": region,
        "value": points[-1][1],
        "previous": points[-2][1],
        "unit": "%",
        "as_of": points[-1][0],
        "history": [{"date": d, "value": v} for d, v in points],
        "source_name": "s",
        "source_url": "https://s.example",
    }


@pytest.fixture(autouse=True)
def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))

    async def overview(force_refresh: bool = False) -> dict[str, Any]:
        return {
            "indicators": [
                _indicator("us_cpi", "US", [("2026-10-01", 3.5), ("2026-11-01", 3.7)]),
                _indicator("us_10y", "US", [("2026-11-02", 4.8), ("2026-12-30", 5.0)]),
                _indicator("cn_lpr_1y", "CN", [("2026-11-20", 3.0), ("2026-12-20", 3)]),
            ]
        }

    async def no_network(owner: str = "") -> list[str]:
        return ["香港证监会公告"]

    monkeypatch.setattr(macro_dashboard, "get_macro_overview", overview)
    monkeypatch.setattr(newsroom, "refresh", no_network)
    monkeypatch.setattr(newsroom, "newsroom", newsroom.Newsroom())


def call(name: str, **args: Any) -> dict[str, Any]:
    return json.loads(asyncio.run(getattr(macro_tools, name).ainvoke(args)))


def test_indicators_and_calendar_can_be_read():
    got = call("get_macro_indicators")
    assert {i["name"]: i["value"] for i in got["indicators"]}["us_cpi"] == 3.7
    assert "released" in got and "upcoming" in got
    only = call("get_macro_indicators", region="cn")["indicators"]
    assert [i["name"] for i in only] == ["cn_lpr_1y"]


def test_a_past_analysis_sees_nothing_published_later():
    token = bind_as_of("2026-11-10")
    try:
        got = call("get_macro_indicators")
    finally:
        reset_as_of(token)
    # November CPI is dated 1 November but came out in December.
    assert [(i["name"], i["value"]) for i in got["indicators"]] == [("us_10y", 4.8)]
    assert "us_cpi" in got["not_available"]
    assert all(r["release_time_bj"] <= "2026-11-10T24" for r in got["released"])
    assert all("actual" not in r and "previous" not in r for r in got["upcoming"])


def _put(title: str, days: float, owner: str = "", marked: bool = False) -> None:
    at = datetime.now(newsroom.SHANGHAI) - timedelta(days=days)
    h = Headline(
        id=title,
        source=newsroom.FLASH,
        title=title,
        published_at=at.isoformat(timespec="seconds"),
        marked=marked,
    )
    NewsStore().save(owner, [h])


def test_news_is_searched_and_private_news_stays_out():
    _put("英伟达发布新芯片", 0.1)
    _put("普通消息", 0.1)
    _put("金价大涨", 0.1, marked=True)
    _put("英伟达：只有甲订阅的消息", 0.1, owner="a")
    got = call("get_financial_news", query="英伟达 NVDA")
    assert [n["title"] for n in got["news"]] == ["英伟达发布新芯片"]
    assert got["sources_not_read"] == ["香港证监会公告"]
    assert [n["title"] for n in call("get_financial_news")["news"]] == ["金价大涨"]


def test_news_after_the_bound_day_is_hidden():
    _put("今天的新闻 非农", 0)
    _put("前天的新闻 非农", 2)
    day = (datetime.now(newsroom.SHANGHAI) - timedelta(days=1)).date().isoformat()
    token = bind_as_of(day)
    try:
        got = call("get_financial_news", query="非农", hours=168)
    finally:
        reset_as_of(token)
    assert [n["title"] for n in got["news"]] == ["前天的新闻 非农"]


def test_roles_that_judge_macro_and_news_have_the_tools():
    have = {n: set(a.allowed_tools) for n, a in all_agents().items()}
    assert {"get_macro_indicators", "get_financial_news"} <= have["macro-analyst"]
    assert {"get_macro_indicators", "get_financial_news"} <= have["anomaly-attribution"]
    assert "get_financial_news" in have["sentiment-analyzer"]
    assert "get_macro_indicators" in have["risk-manager"]


class Model:
    """Looks something up first, then answers with what it found."""

    def __init__(self, can_call: bool = True) -> None:
        self.can_call = can_call
        self.seen: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "Model":
        if not self.can_call:
            raise NotImplementedError
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.seen = list(messages)
        if self.can_call and not isinstance(messages[-1], ToolMessage):
            ask = {"name": "get_macro_indicators", "args": {"region": "US"}, "id": "1"}
            return AIMessage(content="", tool_calls=[ask])
        return AIMessage(content="3.7%")


def test_a_question_without_a_stock_can_look_things_up():
    model = Model()
    assert asyncio.run(ask_with_tools(model, "s", "现在通胀多高")) == "3.7%"
    assert "us_cpi" in model.seen[-1].content


def test_a_model_without_tool_calls_still_answers():
    assert asyncio.run(ask_with_tools(Model(False), "s", "你好")) == "3.7%"
