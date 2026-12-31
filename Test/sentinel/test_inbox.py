"""Messages that another system posts to its own address."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api_auth import is_public, needs_login
from routers import rss as api
from Sentinel.rss import Feed
from Sentinel.rss_watch import RssStore, check_all
from Sentinel.runner import default_rule_analyzer


@pytest.fixture
def client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))
    api._posts.clear()
    app = FastAPI()
    app.include_router(api.router)
    app.include_router(api.post_router)
    return TestClient(app)


def _add(client: TestClient, **values) -> tuple[str, str]:
    body = {"name": "内部风控", "mode": "all", **values}
    got = client.post("/api/v1/rss/inboxes", json=body).json()
    return got["source"]["id"], f"/api/v1/inbox/{got['key']}"


def test_a_posted_message_arrives_and_raises_an_alert(client):
    _, url = _add(client, mode="keywords", keywords=["违约"])
    got = client.post(url, json={"title": "客户甲违约", "text": "逾期 30 天"}).json()
    assert (got["received"], got["new_alerts"]) == (1, 1)
    got = client.post(url, content="普通通知\n明天开会".encode()).json()
    assert (got["received"], got["new_alerts"]) == (1, 0)
    rows = client.get("/api/v1/rss/received").json()["items"]
    by_title = {r["title"]: r for r in rows}
    assert by_title["客户甲违约"]["alert_id"] and not by_title["普通通知"]["alert_id"]
    assert by_title["客户甲违约"]["source"] == "内部风控"


def test_the_same_message_twice_counts_once(client):
    _, url = _add(client)
    message = {"id": 7, "subject": "a", "content": "b"}
    assert client.post(url, json=[message]).json()["received"] == 1
    again = client.post(url, json=message).json()
    assert (again["received"], again["new_alerts"]) == (0, 0)


def test_the_address_is_secret_and_can_be_replaced(client):
    source_id, url = _add(client)
    key = url.rsplit("/", 1)[1]
    listed = client.get("/api/v1/rss/sources").text
    assert key not in listed and "inbox:" not in listed
    assert key not in RssStore().sources("")[0].url
    fresh = client.post(f"/api/v1/rss/inboxes/{source_id}/key").json()["key"]
    assert client.post(url, json={"title": "x"}).status_code == 404
    assert client.post(f"/api/v1/inbox/{fresh}", json={"title": "x"}).is_success


def test_only_posting_to_the_address_needs_no_login(client):
    _, url = _add(client)
    assert is_public("POST", url) and not needs_login("POST", url)
    assert not is_public("GET", url)
    assert not is_public("POST", "/api/v1/rss/inboxes")


def test_bad_input_is_refused_with_a_reason(client):
    source_id, url = _add(client)
    assert client.post(url, content=b'{"title": ').status_code == 400
    assert client.post(url, json={"foo": 1}).status_code == 400
    assert client.post(url, json=[{"title": "x"}] * 11).status_code == 400
    assert client.post(url, content=b"x" * 300_000).status_code == 413
    client.patch(f"/api/v1/rss/sources/{source_id}", json={"paused": True})
    assert client.post(url, json={"title": "x"}).status_code == 409


def test_too_many_posts_are_slowed_down(client, monkeypatch):
    monkeypatch.setattr(api, "POSTS_PER_MINUTE", 2)
    _, url = _add(client)
    codes = [client.post(url, json={"title": str(i)}).status_code for i in range(3)]
    assert codes == [200, 200, 429]


def test_the_patrol_never_fetches_an_inbox(client):
    _add(client)

    async def fetch(url: str):
        raise AssertionError("fetched " + url)

    assert asyncio.run(check_all(analyzer=default_rule_analyzer, fetch=fetch)) == (
        0,
        [],
    )


def test_a_feed_read_lately_waits_for_its_turn(client):
    db = RssStore()
    values = {"name": "a", "mode": "all", "keywords": [], "symbols": [], "push": False}
    source = db.add("", "https://x.example/f", values)
    reads = []

    async def fetch(url: str) -> Feed:
        reads.append(url)
        return Feed("a", [])

    for _ in range(2):  # the second round comes right after the first
        run = check_all(analyzer=default_rule_analyzer, fetch=fetch, older_than_s=600)
        asyncio.run(run)
    assert len(reads) == 1 and source.remind


def test_a_database_from_before_the_reminder_still_opens(tmp_path):
    path = tmp_path / "old.db"
    db = RssStore(path)
    db.db._exec("ALTER TABLE rss_sources DROP COLUMN remind")
    values = {"name": "a", "mode": "all", "keywords": [], "symbols": [], "push": False}
    assert RssStore(path).add("", "https://x.example/f", values).remind
