"""History store. Set FINGENT_TEST_MYSQL_URL to run the same tests against a real MySQL."""

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from Data import history
from Data.history import History

MYSQL = os.environ.get("FINGENT_TEST_MYSQL_URL")


@pytest.fixture(params=["sqlite", "mysql"])
def store(request, tmp_path):
    if request.param == "mysql" and not MYSQL:
        pytest.skip("FINGENT_TEST_MYSQL_URL is not set")
    url = MYSQL if request.param == "mysql" else f"sqlite:///{tmp_path}/new/h.db"
    s = History(url)
    yield s
    s.engine.dispose()


def test_turns_are_kept_in_order(store):
    user, cid = uuid4().hex, uuid4().hex
    store.add("chat", cid, "NVDA 怎么样 📈", {"question": "一"}, user)
    store.add(
        "chat", cid, "later title", {"question": "二", "big": "长" * 100_000}, user
    )
    got = store.get("chat", cid, user)
    assert got["title"] == "NVDA 怎么样 📈"
    assert [i["question"] for i in got["items"]] == ["一", "二"]
    assert len(got["items"][1]["big"]) == 100_000
    assert [r["id"] for r in store.list("chat", user)] == [cid]


def test_users_do_not_see_or_change_each_other(store):
    cid = uuid4().hex
    store.add("chat", cid, "t", {}, "a")
    assert store.get("chat", cid, "b") is None
    assert store.list("chat", "b") == []
    assert store.remove("chat", cid, "b") is False
    with pytest.raises(ValueError):
        store.add("chat", cid, "t", {}, "b")
    assert store.remove("chat", cid, "a") is True
    assert store.get("chat", cid, "a") is None


def test_parallel_writes(store):
    user, cid = uuid4().hex, uuid4().hex
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: store.add("chat", cid, "t", {"i": i}, user), range(24)))
    saved = store.get("chat", cid, user) or {}
    assert sorted(i["i"] for i in saved["items"]) == list(range(24))


def test_reopening_keeps_data(tmp_path):
    url = f"sqlite:///{tmp_path}/h.db"
    History(url).add("backtest", "b1", "AAPL", {"x": 1})
    assert (History(url).get("backtest", "b1") or {})["items"][0]["x"] == 1


def test_chat_is_saved_and_served(monkeypatch):
    import api_server

    class Fake:
        async def run(self, *a, **kw):
            return {"result": "结论", "status": "completed"}

    async def runner(_):
        return Fake()

    monkeypatch.setattr(api_server, "pick_runner", runner)
    client = TestClient(api_server.app, client=("127.0.0.1", 50000))
    user = uuid4().hex
    body = {"user_input": "你好", "user_id": user, "thread_id": uuid4().hex}
    client.post("/api/v1/chat-stream", json=body)
    [row] = client.get("/api/v1/history/chat", params={"user_id": user}).json()[
        "records"
    ]
    assert row["title"] == "你好"
    path = f"/api/v1/history/chat/{row['id']}"
    item = client.get(path, params={"user_id": user}).json()["items"][0]
    assert item["question"] == "你好" and item["response"]["result"] == "结论"
    assert client.get(path).status_code == 404
    assert client.delete(path, params={"user_id": user}).status_code == 200


def test_a_broken_database_does_not_break_the_answer(monkeypatch, capsys):
    monkeypatch.setenv("FINGENT_DATABASE_URL", "sqlite:////nonexistent-dir/x/h.db")
    history.save("chat", "c", "t", {})
    assert "没有保存" in capsys.readouterr().out
