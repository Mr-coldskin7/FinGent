"""Strategies kept as data: what they do, what is refused, who can use them, the assistant."""

import asyncio
import json
import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api_server
from Data import accounts
from Test.backtest.fakes import DAYS, chart, facts, market, model_factory
from Trade import runner
from Trade.engine import Context, EngineConfig, run_engine
from Trade.market_data import MARKETS, parse_payload
from Trade.rules import INDICATORS, Operand, RuleSpec, strategy_class
from Trade.strategies import create_strategy, parameter_grid
from Trade.strategy_assistant import Turn, draft
from routers import strategies as api

WINDOW = {"symbol": "AAPL", "start": "2024-03-01", "end": "2024-05-31"}
FREE = EngineConfig(commission=0, slippage=0, rebalance_threshold=0)


def cond(left, op, right, **more):
    if isinstance(right, tuple):
        right = {"indicator": right[0], "days": right[1]}
    return {
        "left": {"indicator": left[0], "days": left[1], **more},
        "op": op,
        "right": right,
    }


def make(buy, **more) -> RuleSpec:
    return RuleSpec.model_validate({"name": "t", "buy": {"conditions": buy}, **more})


CROSS = {
    "name": "金叉",
    "buy": {"conditions": [cond(("sma", 5), "crosses_above", ("sma", 20))]},
    "sell": {"conditions": [cond(("sma", 5), "crosses_below", ("sma", 20))]},
    "stop_loss": 0.08,
}


def ctx(closes, volumes=None, position=0.0, gain=0.0) -> Context:
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(len(closes))]
    frame = pd.DataFrame(
        {"close": np.array(closes, float), "volume": volumes or [1.0] * len(closes)},
        index=days,
    )
    return Context(days[-1], frame, frame, position, 1.0, 0.0, gain)


def value(indicator, days, closes, volumes=None):
    return Operand(indicator=indicator, days=days).value(ctx(closes, volumes))


def test_indicators_match_hand_computed_values():
    closes = [10, 12, 11, 15, 12]
    assert value("price", None, closes) == 12
    assert value("sma", 3, closes) == pytest.approx(38 / 3)
    assert value("ema", 3, [10, 12]) != value("ema", 3, [10, 12])  # NaN: too short
    assert value("ema", 3, [8, 10, 12]) == pytest.approx(10.5)
    # The breakout levels leave today out, otherwise a close could never exceed them.
    assert value("highest", 3, closes) == 15 and value("lowest", 3, closes) == 11
    assert value("change", 2, closes) == pytest.approx(12 / 11 - 1)
    assert value("drawdown", 4, closes) == pytest.approx(0.2)
    assert value("volume_ratio", 2, [1, 1], [1.0, 3.0]) == pytest.approx(1.5)
    assert value("rsi", 4, closes) == pytest.approx(60.0)  # up 6, down 4
    assert value("rsi", 2, [1, 1, 1]) == 50 and value("rsi", 2, [1, 2, 3]) == 100
    logs = np.diff(np.log(closes[-3:]))
    assert value("volatility", 2, closes) == pytest.approx(
        logs.std(ddof=1) * math.sqrt(252)
    )
    assert value("macd", None, list(range(1, 60))) > 0
    assert math.isnan(value("macd", None, [1, 2, 3]))


def test_rsi_agrees_with_the_one_used_elsewhere():
    from Quant.features import compute_features

    rng = np.random.default_rng(1)
    closes = list(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400))))
    frame = pd.DataFrame({"close": closes, "volume": 1.0})
    assert value("rsi", 14, closes) == pytest.approx(
        compute_features(frame)["rsi14"].iloc[-1], abs=0.05
    )


def test_a_cross_counts_only_on_the_day_it_happens():
    s = create_strategy(
        strategy_class(make([cond(("price", None), "crosses_above", 10)]), "own_x")
    )

    def target(closes):
        out: Any = s.decide(ctx(closes))
        return out.target

    assert target([9, 11]) == 1.0
    assert target([9, 11, 12]) == 0.0
    assert target([11]) == 0.0  # no yesterday to compare with


def test_missing_history_never_trades():
    for op in ("above", "below"):
        s = create_strategy(strategy_class(make([cond(("sma", 200), op, 5)]), "own_x"))
        out: Any = s.decide(ctx([10.0] * 50))
        assert out.target == 0.0


def test_exits_and_their_reasons():
    spec = make(
        [cond(("price", None), "above", 1)],
        sell={"conditions": [cond(("price", None), "above", 50)]},
        stop_loss=0.1,
        take_profit=0.2,
        position=0.5,
    )
    s = create_strategy(strategy_class(spec, "own_x"))

    def out(**kw) -> Any:
        return s.decide(ctx([10, 10], **kw))

    assert out().target == 0.5
    assert out(position=0.5) is None
    assert out(position=0.5, gain=-0.1).reason == "止损"
    assert out(position=0.5, gain=0.2).reason == "止盈"
    both: Any = s.decide(ctx([60, 60], position=0.5))
    assert (both.target, both.reason) == (0.0, "卖出条件成立")
    flat: Any = s.decide(ctx([60, 60]))
    assert flat.target == 0.0  # buy and sell on one day: stay out


def test_stop_loss_uses_the_real_cost_even_across_a_split():
    # Bought near 100, then 85 is a 15% loss. A 2:1 split later must not change that.
    closes = [100.0, 100, 100, 95, 85, 85, 85, 85]
    spec = make([cond(("price", None), "above", 0)], stop_loss=0.1)
    for splits in (None, {DAYS[6]: 2.0}):
        history = parse_payload("AAPL", chart(closes, splits=splits))
        index = history.bars.index
        r = asyncio.run(
            run_engine(
                history,
                history,
                create_strategy(strategy_class(spec, "own_x")).decide,
                index[0],
                index[-1],
                FREE,
                MARKETS["US"],
            )
        )
        sells = [f for f in r.fills if f.side == "sell"]
        assert sells[0].signal_date == DAYS[4].isoformat() and sells[0].reason == "止损"


@pytest.mark.parametrize(
    "bad,why",
    [
        ({"buy": {"conditions": []}}, "at least 1"),
        ({"buy": {"conditions": [cond(("rsi", 14), "below", 130)]}}, "0 到 100"),
        ({"buy": {"conditions": [cond(("change", 5), "above", 30)]}}, "写成小数"),
        ({"buy": {"conditions": [cond(("rsi", 14), "above", ("sma", 5))]}}, "单位不同"),
        ({"buy": {"conditions": [cond(("sma", 5), "above", ("sma", 5))]}}, "自己"),
        ({"buy": {"conditions": [cond(("sma", None), "above", 5)]}}, "天数"),
        ({"buy": {"conditions": [cond(("sma", 9999), "above", 5)]}}, "250"),
        (
            {"buy": {"conditions": [cond(("__import__", 5), "above", 5)]}},
            "Input should",
        ),
        ({"stop_loss": 8}, "0.9"),
        ({"code": "import os"}, "Extra inputs"),
    ],
)
def test_specs_that_make_no_sense_are_refused(bad, why):
    with pytest.raises(ValidationError, match=why):
        RuleSpec.model_validate({**CROSS, **bad})


def test_the_explanation_is_written_from_the_data():
    spec = RuleSpec.model_validate(CROSS)
    assert spec.lines() == [
        "买入到 100% 仓位：5 日均线 上穿 20 日均线",
        "全部卖出：5 日均线 下穿 20 日均线",
        "止损：收盘价比成本低 8% 时全部卖出",
    ]
    assert spec.lines("en")[0] == (
        "Buy to 100% when 5-day average crosses above 20-day average"
    )
    assert make([cond(("price", None), "above", 1)]).lines()[-1] == "买入后不会卖出"
    for key, s in INDICATORS.items():
        text = Operand.model_validate({"indicator": key, "days": 7}).text("zh")
        assert ("7" in text) == s.days


def test_numbers_can_be_adjusted_and_searched():
    cls = strategy_class(RuleSpec.model_validate(CROSS), "own_x")
    names = [p.name for p in cls.params]
    assert names == [
        "buy_1_left_days",
        "buy_1_right_days",
        "sell_1_left_days",
        "sell_1_right_days",
        "stop_loss",
    ]
    changed: Any = create_strategy(cls, {"buy_1_left_days": 7, "stop_loss": 0.2})
    assert changed.live.buy.conditions[0].left.days == 7
    assert changed.live.stop_loss == 0.2
    fresh: Any = create_strategy(cls)
    assert fresh.live.buy.conditions[0].left.days == 5  # no leak between runs
    assert len(parameter_grid(cls)) == 9
    with pytest.raises(ValueError):
        create_strategy(cls, {"buy_1_left_days": 20})  # would compare with itself


# ── the assistant ────────────────────────────────────────────────


class Model:
    def __init__(self, *answers):
        self.answers, self.seen = list(answers), []

    async def ainvoke(self, messages):
        from langchain_core.messages import AIMessage

        self.seen.append(messages)
        return AIMessage(content=self.answers.pop(0))


def ask(model, text="五日线上穿二十日线买", current=None):
    return asyncio.run(draft(model, [Turn(role="user", text=text)], current))


def test_a_wrong_answer_is_sent_back_once_with_the_reason():
    wrong = {**CROSS, "stop_loss": 8}
    model = Model(
        json.dumps({"reply": "好", "strategy": wrong}),
        "```json\n" + json.dumps({"reply": "改好了", "strategy": CROSS}) + "\n```",
    )
    out = ask(model)
    assert out.reply == "改好了" and out.spec and out.spec.stop_loss == 0.08
    assert "stop_loss" in model.seen[1][-1].content

    with pytest.raises(ValueError, match="换一种说法"):
        ask(Model("不是 JSON", "还不是"))


def test_a_question_back_and_the_current_strategy():
    model = Model('{"reply": "想在什么时候买？", "strategy": null}')
    current = RuleSpec.model_validate(CROSS)
    out = ask(model, "随便", current)
    assert out.spec is None and out.reply == "想在什么时候买？"
    assert '"stop_loss":0.08' in model.seen[0][0].content


# ── HTTP ─────────────────────────────────────────────────────────


@pytest.fixture
def client(tmp_path, monkeypatch):
    sources = runner.Sources(market(), facts, model_factory())
    monkeypatch.setenv("FINGENT_DATABASE_URL", f"sqlite:///{tmp_path}/h.db")
    monkeypatch.setattr(api_server.settings, "api_token", "")
    monkeypatch.setattr(runner, "AUDIT_DIR", tmp_path)
    monkeypatch.setattr(runner, "Sources", lambda: sources)
    monkeypatch.setattr(accounts, "limit", accounts.LoginLimit())
    return lambda token="": TestClient(
        api_server.app,
        client=("127.0.0.1", 50000),
        headers={"X-FinGent-Session": token} if token else {},
    )


def test_save_run_change_delete_and_nobody_else_sees_it(client, monkeypatch):
    monkeypatch.setattr(api_server.settings, "require_login", True)

    def register(name):
        body = {"username": name, "password": "correct horse"}
        r = client().post("/api/v1/auth/register", json=body)
        return client(r.json()["token"])

    a, b = register("alice"), register("bob")
    name = a.post("/api/v1/strategies", json=CROSS).json()["name"]

    def own(c):
        found = c.get("/api/v1/backtest-options").json()["strategies"]
        return [s for s in found if s.get("own")]

    assert [s["label"] for s in own(a)] == ["金叉"] and own(b) == []
    assert own(a)[0]["lines"]["zh"][0].startswith("买入到 100%")

    body = {**WINDOW, "mode": "strategy", "strategy": name}
    stream = a.post("/api/v1/backtest-stream", json={**body, "session_id": "s"}).text
    assert "event: final_result" in stream and "金叉" in stream
    folds = {**body, "start": "2023-06-01", "split": "walk_forward", "folds": 2}
    got = a.post("/api/v1/backtest", json=folds).json()
    assert got["success"], got
    refused = b.post("/api/v1/backtest", json=body).json()
    assert not refused["success"] and "不存在" in refused["error"]

    url = f"/api/v1/strategies/{name}"
    assert b.put(url, json=CROSS).status_code == 400
    assert b.delete(url).status_code == 404
    assert a.put(url, json={**CROSS, "name": "新名字"}).status_code == 200
    assert [s["label"] for s in own(a)] == ["新名字"]
    assert a.delete(url).status_code == 200 and own(a) == []


def test_draft_endpoint(client, monkeypatch):
    model = Model(json.dumps({"reply": "好", "strategy": CROSS}))
    monkeypatch.setattr(api, "make_model", lambda: model)
    body = {"turns": [{"role": "user", "text": "金叉买，死叉卖，止损 8%"}]}
    r = client().post("/api/v1/strategies/draft", json=body).json()
    assert r["spec"]["name"] == "金叉" and len(r["lines"]["en"]) == 3

    class Down:
        async def ainvoke(self, _):
            raise RuntimeError("401 bad key")

    monkeypatch.setattr(api, "make_model", Down)
    r = client().post("/api/v1/strategies/draft", json=body)
    assert r.status_code == 502 and "401 bad key" in r.json()["detail"]


def test_rules_filled_in_by_hand_are_checked_without_a_model(client):
    r = client().post("/api/v1/strategies/check", json=CROSS).json()
    assert r["spec"]["stop_loss"] == 0.08 and len(r["lines"]["zh"]) == 3
    bad = {**CROSS, "buy": {"conditions": [cond(("sma", 5), "above", ("rsi", 14))]}}
    r = client().post("/api/v1/strategies/check", json=bad)
    assert r.status_code == 422 and "单位不同" in r.text
