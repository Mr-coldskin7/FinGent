"""Read any public RSS or Atom feed. The address comes from a person, so it is not trusted:
only public hosts on the usual ports, a small body, few redirects and no XML entities."""

from __future__ import annotations

import asyncio
import hashlib
import html
import ipaddress
import re
import socket
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
import yaml

from Sentinel.news_monitor import SHANGHAI, _parse_pubdate

FEEDS_PATH = Path(__file__).resolve().parents[1] / "config" / "rss_feeds.yaml"
MAX_BYTES = 3_000_000
MAX_ITEMS = 100
MAX_REDIRECTS = 3
TOTAL_SECONDS = 20.0
# Local proxies answer every name with an address of this range and resolve it themselves.
_PROXY_NET = ipaddress.ip_network("198.18.0.0/15")


class FeedError(ValueError):
    """The message is shown to the user as it is."""


@dataclass(frozen=True)
class FeedItem:
    key: str
    title: str
    summary: str
    url: str
    published_at: str  # ISO, Beijing time


@dataclass(frozen=True)
class Feed:
    title: str
    items: list[FeedItem]  # newest first


def suggested_feeds() -> list[dict[str, str]]:
    return yaml.safe_load(FEEDS_PATH.read_text(encoding="utf-8"))["feeds"]


# ───────────────────────── download ─────────────────────────
def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


async def _public_address(host: str, port: int) -> str:
    """An address of the host. Every address must be public, or the host is refused."""
    try:
        found = await asyncio.get_running_loop().getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        )
    except (OSError, UnicodeError) as e:
        raise FeedError("找不到这个网站，请检查链接") from e
    addresses = [str(entry[4][0]) for entry in found]
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        proxied = ip.version == 4 and ip in _PROXY_NET and not _is_ip(host)
        if not proxied and (not ip.is_global or ip.is_multicast):
            raise FeedError("只能使用公开网站的链接")
    if not addresses:
        raise FeedError("找不到这个网站，请检查链接")
    return addresses[0]


def check_url(raw: str) -> httpx.URL:
    try:
        url = httpx.URL(raw.strip())
    except (httpx.InvalidURL, TypeError) as e:
        raise FeedError("链接格式不对") from e
    if url.scheme not in ("http", "https") or not url.host:
        raise FeedError("请填写 http:// 或 https:// 开头的链接")
    if url.userinfo or url.port not in (None, 80, 443):
        raise FeedError("链接不能带账号密码或特殊端口")
    return url.copy_with(fragment=None)


async def _download(raw_url: str, client: httpx.AsyncClient) -> tuple[bytes, str]:
    url = check_url(raw_url)
    for _ in range(MAX_REDIRECTS + 1):
        port = url.port or (443 if url.scheme == "https" else 80)
        address = await _public_address(url.host, port)
        # Connect to the address just checked, so the name cannot change in between.
        request = client.build_request(
            "GET",
            url.copy_with(host=address),
            headers={
                "Host": url.netloc.decode("ascii"),
                "User-Agent": "FinGent-Sentinel/1.0",
                "Accept": "application/rss+xml, application/atom+xml, text/xml, */*;q=0.5",
                "Accept-Encoding": "identity",
            },
            extensions={"sni_hostname": url.raw_host.decode("ascii")},
        )
        response = await client.send(request, stream=True)
        try:
            if response.is_redirect:
                target = response.headers.get("location", "")
                url = check_url(urljoin(str(url), target))
                continue
            if response.status_code != 200:
                raise FeedError(f"网站返回错误 {response.status_code}")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    raise FeedError("内容太大，无法读取")
            return bytes(body), response.headers.get("content-type", "")
        finally:
            await response.aclose()
    raise FeedError("跳转次数太多")


async def fetch_feed(url: str, client: httpx.AsyncClient | None = None) -> Feed:
    own = client or httpx.AsyncClient(timeout=10.0, trust_env=False)
    try:
        async with asyncio.timeout(TOTAL_SECONDS):
            body, content_type = await _download(url, own)
    except TimeoutError as e:
        raise FeedError("网站响应太慢") from e
    except httpx.HTTPError as e:
        raise FeedError("连接失败，请稍后再试") from e
    finally:
        if client is None:
            await own.aclose()
    return parse_feed(body, url=url, content_type=content_type)


# ───────────────────────── parse ─────────────────────────
def _decode(body: bytes, content_type: str) -> str:
    """The XML parser cannot read GBK or Big5, so decode here."""
    if body.startswith((b"\xff\xfe", b"\xfe\xff")):
        return body.decode("utf-16", "replace")
    declared = re.search(rb"""<\?xml[^>]*encoding=["']([\w.-]+)["']""", body[:300])
    header = re.search(r"charset=[\"']?([\w.-]+)", content_type, re.I)
    name = declared.group(1).decode() if declared else header.group(1) if header else ""
    try:
        return body.decode(name or "utf-8", "replace").lstrip("\ufeff")
    except LookupError:
        return body.decode("utf-8", "replace").lstrip("\ufeff")


def _name(node: ET.Element) -> str:
    return node.tag.rsplit("}", 1)[-1].lower() if isinstance(node.tag, str) else ""


def _text(node: ET.Element, *names: str) -> str:
    """The first of these children that has text, without markup."""
    for name in names:
        for child in node:
            if _name(child) != name:
                continue
            raw = "".join(child.itertext())
            plain = re.sub(r"<[^>]*>", " ", html.unescape(raw))
            plain = " ".join(html.unescape(plain).split())
            if plain:
                return plain
    return ""


def _link(node: ET.Element, base: str) -> str:
    links = [c for c in node if _name(c) == "link"]
    links.sort(key=lambda c: c.get("rel", "alternate") != "alternate")
    for child in links:
        found = urljoin(base, (child.get("href") or child.text or "").strip())
        if found.startswith(("https://", "http://")) and found != base:
            return found
    return ""


def parse_feed(body: bytes, *, url: str = "", content_type: str = "") -> Feed:
    text = _decode(body, content_type)
    if "<!ENTITY" in text:
        raise FeedError("这个链接的内容不安全，无法读取")
    try:
        root = ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", text, count=1).strip())
    except ET.ParseError as e:
        raise FeedError("这个链接不是 RSS 或 Atom") from e
    if _name(root) not in ("rss", "rdf", "feed"):
        raise FeedError("这个链接不是 RSS 或 Atom")

    now = datetime.now(SHANGHAI)
    now_iso = now.isoformat(timespec="seconds")
    items: dict[str, FeedItem] = {}
    for node in root.iter():
        if _name(node) not in ("item", "entry"):
            continue
        title = _text(node, "title") or _text(node, "description", "summary")[:80]
        if not title:
            continue
        link = _link(node, url)
        raw_date = _text(node, "pubdate", "published", "updated", "date")
        try:
            published = _parse_pubdate(raw_date)[1]
        except ValueError:  # missing or unreadable
            published = now_iso
        identity = _text(node, "guid", "id") or link or title
        key = hashlib.sha256(identity.encode()).hexdigest()[:32]
        items.setdefault(
            key,
            FeedItem(
                key=key,
                title=title[:300],
                summary=(
                    _text(node, "description", "summary", "encoded", "content") or title
                )[:1000],
                url=link[:2000],
                published_at=min(
                    published, now_iso, key=lambda t: datetime.fromisoformat(t)
                ),
            ),
        )
    newest = sorted(
        items.values(),
        key=lambda i: datetime.fromisoformat(i.published_at),
        reverse=True,
    )
    channel = next((n for n in root if _name(n) == "channel"), root)
    return Feed(title=_text(channel, "title")[:80], items=newest[:MAX_ITEMS])


# ───────────────────────── match ─────────────────────────
def match_keywords(text: str, keywords: list[str]) -> list[str]:
    """Latin words match whole words only, so that AI does not match "said"."""
    lowered = text.lower()
    hits = []
    for word in keywords:
        w = word.lower()
        pattern = re.escape(w)
        if re.match(r"[a-z0-9]", w):
            pattern = r"(?<![a-z0-9])" + pattern
        if re.search(r"[a-z0-9]$", w):
            pattern += r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            hits.append(word)
    return hits


def is_recent(item: FeedItem, days: int = 7) -> bool:
    age = datetime.now(SHANGHAI) - datetime.fromisoformat(item.published_at)
    return age <= timedelta(days=days)


def as_public(item: FeedItem) -> dict[str, Any]:
    return {"title": item.title, "url": item.url, "published_at": item.published_at}
