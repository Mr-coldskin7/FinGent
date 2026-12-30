"""Reading feeds from addresses a person typed: what is refused, and what is understood."""

from __future__ import annotations

import socket

import httpx
import pytest

from Sentinel import rss
from Sentinel.rss import FeedError, match_keywords, parse_feed

RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Fed</title>
<item><title>Old &amp;amp; calm</title><link>https://x.example/1</link><guid>1</guid>
<pubDate>Mon, 01 Dec 2025 10:00:00 GMT</pubDate></item>
<item><title><![CDATA[<b>Rate</b> hike]]></title><link>/2</link><guid>2</guid>
<description>&lt;p&gt;Up &lt;i&gt;25bp&lt;/i&gt;&lt;/p&gt;</description>
<pubDate>Tue, 02 Dec 2025 10:00:00 GMT</pubDate></item>
<item><title>Bad link</title><link>javascript:alert(1)</link><guid>3</guid>
<pubDate>Sun, 30 Nov 2025 10:00:00 GMT</pubDate></item></channel></rss>"""


def test_rss_is_read_newest_first_without_markup_or_unsafe_links():
    feed = parse_feed(RSS, url="https://x.example/feed")
    assert feed.title == "Fed"
    assert [i.title for i in feed.items] == ["Rate hike", "Old & calm", "Bad link"]
    assert feed.items[0].summary == "Up 25bp"
    assert feed.items[0].url == "https://x.example/2"
    assert feed.items[0].published_at == "2025-12-02T18:00:00+08:00"
    assert feed.items[2].url == ""


def test_atom_and_chinese_encodings_are_read():
    atom = """<feed xmlns="http://www.w3.org/2005/Atom"><title>A</title><entry><id>t:1</id>
    <title>更新</title><link rel="self" href="https://x.example/self"/>
    <link href="https://x.example/a"/><updated>2025-12-01T00:00:00Z</updated></entry></feed>"""
    item = parse_feed(atom.encode()).items[0]
    assert (item.title, item.url) == ("更新", "https://x.example/a")
    gbk = '<?xml version="1.0" encoding="gb2312"?><rss><channel><item><title>利率</title></item></channel></rss>'
    assert parse_feed(gbk.encode("gbk")).items[0].title == "利率"


@pytest.mark.parametrize(
    "body",
    [
        b"<html><body>hi</body></html>",
        b"not xml",
        b"",
        b'<!DOCTYPE r [<!ENTITY a "b">]><rss><channel/></rss>',
    ],
)
def test_other_content_is_refused(body):
    with pytest.raises(FeedError):
        parse_feed(body)


def test_latin_keywords_match_whole_words():
    assert match_keywords("He said rates rise", ["AI", "rates"]) == ["rates"]
    assert match_keywords("AI加息预期", ["ai", "加息", "降息"]) == ["ai", "加息"]


@pytest.mark.parametrize(
    "url",
    [
        "ftp://x.example/a",
        "x.example",
        "https://user@x.example/",
        "http://x.example:6379/",
        "file:///etc/passwd",
    ],
)
def test_unusual_addresses_are_refused(url):
    with pytest.raises(FeedError):
        rss.check_url(url)


def _dns(monkeypatch, table: dict[str, str]):
    async def lookup(self, host, port, **_):
        if host not in table:
            raise socket.gaierror
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (table[host], port))]

    monkeypatch.setattr("asyncio.base_events.BaseEventLoop.getaddrinfo", lookup)


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "100.64.0.1"],
)
async def test_names_of_internal_hosts_are_refused(monkeypatch, address):
    _dns(monkeypatch, {"evil.example": address})
    with pytest.raises(FeedError, match="公开网站"):
        await rss._public_address("evil.example", 443)


async def test_proxy_addresses_count_only_for_names(monkeypatch):
    _dns(monkeypatch, {"fed.example": "198.18.0.9", "198.18.0.9": "198.18.0.9"})
    assert await rss._public_address("fed.example", 443) == "198.18.0.9"
    with pytest.raises(FeedError):
        await rss._public_address("198.18.0.9", 80)


async def test_the_checked_address_is_used_and_redirects_are_checked(monkeypatch):
    _dns(monkeypatch, {"a.example": "8.8.8.8", "in.example": "10.0.0.1"})
    asked: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if request.url.path == "/feed":
            return httpx.Response(200, content=RSS)
        if request.url.path == "/big":
            return httpx.Response(200, content=b"x" * (rss.MAX_BYTES + 1))
        if request.url.path == "/loop":
            return httpx.Response(302, headers={"location": "/loop"})
        return httpx.Response(302, headers={"location": "http://in.example/"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        feed = await rss.fetch_feed("https://a.example/feed", client)
        assert len(feed.items) == 3
        assert asked[0].url.host == "8.8.8.8"
        assert asked[0].headers["host"] == "a.example"
        assert asked[0].extensions["sni_hostname"] == "a.example"
        for path, message in (
            ("big", "太大"),
            ("loop", "跳转"),
            ("internal", "公开网站"),
        ):
            with pytest.raises(FeedError, match=message):
                await rss.fetch_feed(f"https://a.example/{path}", client)
    assert all(r.url.host == "8.8.8.8" for r in asked)
