"""Accounts: login, and that nobody can reach another person's data."""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import api_server
from Data import accounts, history
from Data.find_symbol import find_symbol
from Data.memory import MemoryManager
from Data import positions as pos
from LLM.holdings_note import holdings_note, set_note, write_note
from routers import accounts as api
from Sentinel import stock_news
from Sentinel.portfolios import followed
from Sentinel.schemas import Event, RiskAlert
from Sentinel.store import SentinelStore

PASSWORD = "correct horse"
QUOTES = {
    "NVDA": (100.0, -1.2),
    "0700.HK": (400.0, 1.8),
    "HKD=X": (8.0, 0.0),
}


async def fake_quotes(symbols, **_):
    return [
        {"symbol": s, "name": s, "price": p, "changePercent": c}
        for s in symbols
        if (found := QUOTES.get(s))
        for p, c in [found]
    ]


@pytest.fixture(autouse=True)
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("FINGENT_DATABASE_URL", f"sqlite:///{tmp_path}/h.db")
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))
    monkeypatch.setattr(api_server.settings, "require_login", True)
    monkeypatch.setattr(api_server.settings, "api_token", "")
    monkeypatch.setattr(api, "get_settings", lambda: api_server.settings)
    monkeypatch.setattr(pos, "fetch_us_quotes", fake_quotes)
    monkeypatch.setattr(accounts, "limit", accounts.LoginLimit())
    stock_news._cache.clear()
    pos._recent.clear()


def client(token=""):
    headers = {"X-FinGent-Session": token} if token else {}
    return TestClient(api_server.app, client=("127.0.0.1", 50000), headers=headers)


def register(name, **extra):
    body = {"username": name, "password": PASSWORD, **extra}
    r = client().post("/api/v1/auth/register", json=body)
    assert r.status_code == 200, r.text
    return client(r.json()["token"]), r.json()["user"]["id"], r.json()["token"]


def test_every_protected_route_needs_a_login():
    open_paths = {"/api/v1/auth/login", "/api/v1/auth/register", "/api/v1/auth/me"}
    checked = 0
    for path, methods in api_server.app.openapi()["paths"].items():
        for method in methods:
            url = path.replace("{", "").replace("}", "")
            if path in open_paths or not api_server.needs_login(method, url):
                continue
            r = client().request(method, url)
            assert (r.status_code, r.json().get("code")) == (401, "login_required"), url
            checked += 1
    assert checked > 30


def test_register_login_logout():
    me, uid, token = register("小明")
    assert me.get("/api/v1/auth/me").json()["user"] == {"id": uid, "username": "小明"}
    assert me.get("/api/v1/holdings").json()["holdings"] == []
    again = {"username": " 小明 ", "password": PASSWORD}
    assert client().post("/api/v1/auth/login", json=again).json()["user"]["id"] == uid
    me.post("/api/v1/auth/logout")
    assert me.get("/api/v1/holdings").status_code == 401
    assert client("made-up").get("/api/v1/holdings").status_code == 401


@pytest.mark.parametrize(
    "name,password,says",
    [("a", PASSWORD, "用户名"), ("a b", PASSWORD, "用户名"), ("bob", "short", "密码")],
)
def test_bad_registrations(name, password, says):
    r = client().post(
        "/api/v1/auth/register", json={"username": name, "password": password}
    )
    assert r.status_code == 400 and says in r.json()["detail"]


def test_names_are_unique_whatever_the_case():
    register("Alice")
    r = client().post(
        "/api/v1/auth/register", json={"username": "alice", "password": PASSWORD}
    )
    assert r.status_code == 400 and "已经有人" in r.json()["detail"]


def test_guessing_passwords_is_slowed_down():
    register("alice")

    def attempt(password):
        body = {"username": "alice", "password": password}
        return client().post("/api/v1/auth/login", json=body).json()

    for _ in range(5):
        assert attempt("wrong password")["detail"] == "用户名或密码不对"
    assert "一分钟后" in attempt(PASSWORD)["detail"]


def test_the_database_holds_no_usable_secret(tmp_path):
    _, _, token = register("alice")
    raw = b"".join(p.read_bytes() for p in tmp_path.glob("h.db*"))
    assert b"alice" in raw
    assert PASSWORD.encode() not in raw and token.encode() not in raw


def test_an_expired_session_is_refused(monkeypatch):
    monkeypatch.setattr(accounts, "SESSION_DAYS", -1)
    me, _, _ = register("alice")
    assert me.get("/api/v1/holdings").status_code == 401


def put(who, query, **how):
    return who.put("/api/v1/holdings", json={"query": query, **how})


def test_holdings_are_private_and_checked():
    a, _, _ = register("alice")
    b, _, _ = register("bob")
    found = a.get("/api/v1/holdings/lookup", params={"query": "腾讯"}).json()
    assert (found["symbol"], found["price"], found["currency"]) == (
        "0700.HK",
        400.0,
        "HKD",
    )
    assert put(a, "英伟达", shares=30).json()["symbol"] == "NVDA"
    # HK$8,000 at HK$400 = 20 shares, worth US$1,000 of a US$4,000 portfolio
    assert put(a, "700", amount=8000).json()["shares"] == 20
    assert put(a, "没有这家公司").status_code == 404
    assert put(a, "ZZZZZ").status_code == 404
    assert put(a, "NVDA", shares=1, amount=1).status_code == 422
    assert put(a, "NVDA", shares=-1).status_code == 422
    rows = a.get("/api/v1/holdings").json()["holdings"]
    assert [(r["symbol"], r["shares"], r["value"], r["weight"]) for r in rows] == [
        ("NVDA", 30, 3000, 0.75),
        ("0700.HK", 20, 8000, 0.25),
    ]
    assert put(a, "NVDA").status_code == 200  # back to watching, no second row
    rows = a.get("/api/v1/holdings").json()["holdings"]
    assert [(r["shares"], r["weight"]) for r in rows] == [(None, None), (20, 1.0)]

    assert b.get("/api/v1/holdings").json()["holdings"] == []
    assert b.delete("/api/v1/holdings/NVDA").status_code == 404
    assert a.delete("/api/v1/holdings/NVDA").status_code == 200


def test_a_missing_quote_is_shown_as_missing_but_keeps_the_weight(monkeypatch):
    a, _, _ = register("alice")
    put(a, "NVDA", shares=30)
    put(a, "700", shares=20)

    async def down(symbols, **_):
        return []

    monkeypatch.setattr(pos, "fetch_us_quotes", down)
    assert put(a, "NVDA", shares=30).status_code == 200  # a short outage is bridged
    pos._recent.clear()
    rows = a.get("/api/v1/holdings").json()["holdings"]
    assert [(r["price"], r["value"], r["weight"]) for r in rows] == [
        (None, None, 0.75),
        (None, None, 0.25),
    ]


def test_the_consultation_uses_my_positions_only():
    a, uid, _ = register("alice")
    assert followed(uid)[1] is False  # samples until something is added
    put(a, "NVDA", shares=3)
    put(a, "700")
    [mine], own = followed(uid)
    assert own and [h.symbol for h in mine.holdings] == ["NVDA", "0700.HK"]
    from Risk.desk import LiveRequest

    [sent] = LiveRequest(event="一条新闻").risk_request(uid).portfolios
    assert [(h.symbol, h.weight) for h in sent.holdings] == [("NVDA", 1.0)]


@pytest.mark.parametrize("path", ["/api/v1/chat", "/api/v1/chat-stream"])
def test_agents_read_only_the_holdings_that_were_shared(monkeypatch, path):
    seen = []

    class Fake:
        async def run(self, *a, **kw):
            seen.append(holdings_note())
            return {"result": "", "status": "completed"}

    async def runner(_):
        return Fake()

    monkeypatch.setattr(api_server, "pick_runner", runner)
    a, _, _ = register("alice")
    b, _, _ = register("bob")
    put(a, "NVDA", shares=30)
    a.post(path, json={"user_input": "你好"})
    put(a, "700", shares=20, agent_sees=True)
    a.post(path, json={"user_input": "你好"})
    b.post(path, json={"user_input": "你好"})
    assert seen[0] == "" and seen[2] == ""
    assert "腾讯控股（0700.HK）：20 股，占下列持仓市值的 100%" in seen[1]
    assert "英伟达" not in seen[1] and "NVDA" not in seen[1]


async def test_the_note_reaches_the_prompts_of_both_engines():
    from types import SimpleNamespace
    from typing import Any, cast

    from LLM.agentic.capability import build_task_prompt
    from LLM.graph import FinGraph

    row = {
        "symbol": "NVDA",
        "name": "英伟达",
        "shares": 3.0,
        "price_usd": 100.0,
        "agent_sees": True,
    }
    asked = []

    class Model:
        async def ainvoke(self, messages):
            asked.append(messages[0].content)
            return SimpleNamespace(content="好")

    graph = cast(Any, SimpleNamespace(preprocessor=SimpleNamespace(model=Model())))
    deps = cast(Any, SimpleNamespace(user_input="q", memory_manager=None))
    task = cast(Any, SimpleNamespace(task="t", agent="a"))
    question = cast(Any, {"input": "我的持仓风险大吗"})
    try:
        set_note(write_note([row]))
        assert "3 股" in await build_task_prompt(deps, task, "NVDA", {})
        await FinGraph._chat(graph, question)
        assert "3 股" in asked[0]
        set_note("")
        assert "持仓" not in await build_task_prompt(deps, task, "NVDA", {})
        await FinGraph._chat(graph, question)
        assert "没有让你看到" in asked[1] and "3 股" not in asked[1]
    finally:
        set_note("")


@pytest.mark.parametrize(
    "question,entities,intent",
    [
        ("我的持仓风险大吗", {"symbols": [], "names": [], "code": []}, "CHAT"),
        ("我的持仓里英伟达要减吗", {"symbols": ["英伟达"], "code": ["NVDA"]}, "RISK"),
        ("英伟达风险大吗", {"symbols": ["英伟达"], "code": ["NVDA"]}, "RISK"),
        ("这只股票风险大吗", {}, "RISK"),
    ],
)
async def test_only_questions_about_all_holdings_skip_the_analysis(
    question, entities, intent
):
    from typing import Any, cast

    from LLM.graph import FinGraph

    class Parser:
        async def async_parse(self, *_, **__):
            return {
                "status": "ready",
                "intent": {"type": "RISK"},
                "entities": entities,
            }

    graph = FinGraph.__new__(FinGraph)
    graph.preprocessor = cast(Any, Parser())
    out = await graph._preprocess(cast(Any, {"input": question, "thread_id": "t"}))
    assert out["parse_result"]["intent"]["type"] == intent


def _alert(store, n):
    at = "2026-12-29T10:00:00+08:00"
    event = Event(
        event_id=f"evt_{n}",
        event_type="news_event",
        symbol="NVDA",
        title=n,
        occurred_at=at,
        detected_at=at,
    )
    store.save_event(event)
    alert = RiskAlert(
        alert_id=f"alt_{n}", event_id=event.event_id, risk_level="HIGH", created_at=at
    )
    store.save_alert(alert)
    return event


def test_alerts_are_private_and_never_exported_or_pushed():
    a, uid, _ = register("alice")
    b, _, _ = register("bob")
    private = _alert(SentinelStore(owner=uid), "mine")
    shared = SentinelStore()
    _alert(shared, "patrol")

    def seen(who):
        found = who.get("/api/v1/alerts").json()["alerts"]
        # Every account also has its own copies of the simulated bank cases.
        return {x["alert_id"] for x in found if not x["is_simulated"]}

    assert seen(a) == {"alt_mine", "alt_patrol"} and seen(b) == {"alt_patrol"}
    assert a.get("/api/v1/alerts").json()["counts"]["HIGH"] == 2
    assert b.get("/api/v1/alerts").json()["counts"]["HIGH"] == 1
    assert b.get("/api/v1/alerts/alt_mine").status_code == 404
    assert b.post("/api/v1/alerts/alt_mine/ignore", json={}).status_code == 404
    # The patrol, the push and the replay export use a store without an owner.
    assert [x.alert_id for x in shared.list_alerts()] == ["alt_patrol"]
    assert [x.alert_id for x in shared.list_unpushed_alerts()] == ["alt_patrol"]
    assert [e.event_id for e in shared.list_events()] == ["evt_patrol"]
    assert shared.save_event(private) is True  # news to the sentinel
    assert shared.save_event(private) is False


def test_claimed_user_ids_are_ignored(monkeypatch):
    class Fake:
        async def run(self, *a, **kw):
            return {"result": kw["user_id"], "status": "completed"}

    async def runner(_):
        return Fake()

    monkeypatch.setattr(api_server, "pick_runner", runner)
    a, uid, _ = register("alice")
    b, bob, _ = register("bob")
    body = {"user_input": "你好", "thread_id": uuid4().hex, "user_id": bob}
    assert a.post("/api/v1/chat", json=body).json()["result"] == uid
    assert len(a.get("/api/v1/history/chat").json()["records"]) == 1
    look = b.get("/api/v1/history/chat", params={"user_id": uid})
    assert look.json()["records"] == []
    for path in ("/api/v1/chat", "/api/v1/chat-stream"):
        assert b.post(path, json=body).status_code == 404


def test_old_records_move_to_the_new_account(tmp_path):
    history.save("chat", "c1", "旧对话", {}, "user_1_x")
    history.save("backtest", "b1", "旧回测", {}, "")
    a, uid, _ = register("alice", previous_user_id="user_1_x")
    assert len(a.get("/api/v1/history/chat").json()["records"]) == 1
    assert len(a.get("/api/v1/history/backtest").json()["records"]) == 1
    # Naming someone's account id takes nothing from them.
    b, _, _ = register("bob", previous_user_id=uid)
    assert b.get("/api/v1/history/chat").json()["records"] == []

    mm = MemoryManager(db_path=str(tmp_path / "m.db"))
    with mm._sync_conn() as c:
        for user in ("user_1_x", uid, "global"):
            c.execute(
                "INSERT INTO user_rules (user_id, agent_name, rule_text) VALUES (?, 'ALL', 'r')",
                (user,),
            )
        c.commit()
    for old in ("user_1_x", uid, "global"):
        mm.adopt_user(old, "acct_new")
    with mm._sync_conn() as c:
        users = [r[0] for r in c.execute("SELECT user_id FROM user_rules ORDER BY id")]
    assert users == ["acct_new", uid, "global"]


RSS = """<rss><channel>
<item><title>Nvidia faces export ban</title><link>https://n/1</link></item>
<item><title>Nvidia opens an office</title><link>https://n/2</link></item>
</channel></rss>"""


async def test_news_marks_risk_merges_copies_and_reports_failures(monkeypatch):
    calls = []

    async def rss(symbol):
        calls.append(symbol)
        return None if symbol == "MSFT" else RSS

    async def filings(symbols, **_):
        return [], []

    monkeypatch.setattr(stock_news, "default_yahoo_rss_fetcher", rss)
    monkeypatch.setattr(stock_news, "fetch_8k_events", filings)
    items, failed = await stock_news.stock_news(["NVDA", "0700.HK", "MSFT"])
    assert failed == ["MSFT"]
    assert {i["title"]: i["risk"] for i in items} == {
        "Nvidia faces export ban": True,
        "Nvidia opens an office": False,
    }
    assert all(i["symbols"] == ["NVDA", "0700.HK"] for i in items)
    from Risk.schemas import MarketEvent

    assert MarketEvent.model_validate(items[1]["event"]).symbol == "NVDA"
    await stock_news.stock_news(["NVDA", "MSFT"])
    assert calls == ["NVDA", "0700.HK", "MSFT", "MSFT"]  # only the failure is retried


@pytest.mark.parametrize(
    "typed,symbol",
    [
        ("英伟达", "NVDA"),
        ("brk-b", "BRK-B"),
        ("700", "0700.HK"),
        ("600519", "600519.SS"),
        ("sz000001", "000001.SZ"),
        ("平安银行", "000001.SZ"),
        ("没有这家公司", None),
    ],
)
def test_find_symbol(typed, symbol):
    assert (find_symbol(typed) or (None,))[0] == symbol
