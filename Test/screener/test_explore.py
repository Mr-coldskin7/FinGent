import json

import pytest

from Screener.explore import explore
from Test.screener.conftest import NOW, FakeFetch, FakeModel

ROLES = {"a": ("技术面", "看趋势"), "b": ("风控", "看风险"), "c": ("基本面", "看公司")}


class RoleModel:
    """Each role looks at two board stocks and nominates what `choice` says."""

    def __init__(self, choice, looks=("NVDA", "AMD", "ZZZZ")):
        self.choice, self.looks, self.prompts = choice, looks, []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        label = prompt.split("。")[0].removeprefix("你是")
        if "你要求细看" not in prompt:
            return FakeReply({"look": list(self.looks)})
        symbol, interest = self.choice[label]
        return FakeReply(
            {"symbol": symbol, "interest": interest, "reason": f"{label}|理由"}
        )


class FakeReply:
    def __init__(self, data):
        self.content = json.dumps(data, ensure_ascii=False)


async def board_symbols():
    r = await explore(None, "你们自己选", ROLES, fetch=FakeFetch(), now=NOW)
    return [b.symbol for b in r.board]


async def test_roles_choose_and_the_most_nominated_wins():
    x, y, *_ = await board_symbols()
    model = RoleModel(
        {"技术面": (x, 10), "风控": (y, 3), "基本面": (y, 4)}, (x, y, "ZZZZ")
    )
    seen = []
    r = await explore(
        model,
        "你们自己选",
        ROLES,
        fetch=FakeFetch(),
        now=NOW,
        on_nomination=seen.append,
    )
    assert r.symbols == [y, x] and len(seen) == 3
    assert all(n.looked_at == [x, y] for n in r.nominations)  # unknown ticker dropped
    assert f"（{y}）**：2/3 个角色提名" in r.answer and "技术面／理由" in r.answer
    detail = next(p for p in model.prompts if "你要求细看" in p)
    assert "最近10个收盘价" in detail


async def test_a_role_cannot_nominate_what_it_did_not_look_at():
    x, y, *_ = await board_symbols()
    model = RoleModel({"技术面": (x, 5), "风控": ("ZZZZ", 9), "基本面": (y, 9)}, (x,))
    r = await explore(model, "你们自己选", ROLES, fetch=FakeFetch(), now=NOW)
    assert r.symbols == [x]
    assert [bool(n.error) for n in r.nominations] == [False, True, True]
    assert "未完成提名：风控、基本面" in r.answer


async def test_model_failure_never_invents_a_choice():
    model = FakeModel(*[RuntimeError("down")] * 3)
    r = await explore(model, "你们自己选", ROLES, fetch=FakeFetch(), now=NOW)
    assert r.symbols == [] and r.board and "没有替 Agent 作选择" in r.answer


@pytest.mark.parametrize(
    "question, markets",
    [("自己选港股", {"HK"}), ("自己选美股", {"US"}), ("自己选", {"US", "HK"})],
)
async def test_market_scope(question, markets):
    r = await explore(None, question, ROLES, fetch=FakeFetch(), now=NOW)
    assert {b.market for b in r.board} <= markets and len(r.board) >= 8


async def test_a_shares_and_missing_data_are_stated():
    assert "A 股" in (await explore(None, "自己选A股", ROLES)).answer

    async def nothing(*_):
        return []

    r = await explore(None, "自己选", ROLES, fetch=nothing, now=NOW)
    assert "行情数据暂不可用" in r.answer and not r.symbols


async def test_a_reply_without_json_gets_one_retry():
    x, *_ = await board_symbols()
    model = FakeModel(
        "我想看看", f'{{"look": ["{x}"]}}', f'{{"symbol": "{x}", "interest": 7}}'
    )
    r = await explore(model, "自己选", {"a": ROLES["a"]}, fetch=FakeFetch(), now=NOW)
    assert r.symbols == [x] and not model.replies
