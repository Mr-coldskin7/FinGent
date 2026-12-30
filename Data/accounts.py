"""Accounts, login sessions and each person's own holdings.

They live in the same database as the history (`Data/history.py`). Passwords are stored as
salted scrypt hashes and session tokens as SHA-256 hashes, so a copy of the database logs
nobody in. `current_user` is set once per request by the middleware in `api_server.py`;
endpoints use `owner()` instead of trusting a user id sent by the browser.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

from sqlalchemy import (
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from Data.history import _opts, _records, get_history

SESSION_DAYS = 30
MAX_HOLDINGS = 50
MIN_PASSWORD, MAX_PASSWORD = 8, 128
ID_PREFIX = "acct_"
_NAME = re.compile(r"[\w\-.一-鿿]{2,32}")
_SCRYPT: dict[str, Any] = {"n": 2**14, "r": 8, "p": 1}

current_user: ContextVar[str] = ContextVar("fingent_user", default="")

_meta = MetaData()
_users = Table(
    "fingent_users",
    _meta,
    Column("id", String(64), primary_key=True),
    Column("name_key", String(64), nullable=False, unique=True),  # lower case
    Column("username", String(64), nullable=False),
    Column("password", String(200), nullable=False),
    Column("created_at", String(32), nullable=False),
    **_opts,
)
_sessions = Table(
    "fingent_sessions",
    _meta,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", String(64), nullable=False, index=True),
    Column("expires_at", String(32), nullable=False),
    **_opts,
)
_holdings = Table(
    "fingent_holdings",
    _meta,
    Column("user_id", String(64), primary_key=True),
    Column("symbol", String(24), primary_key=True),
    Column("name", String(120), nullable=False),
    Column("shares", Float),  # NULL = only watched
    Column("price_usd", Float),  # last known price, to weigh the holdings
    Column("agent_sees", Integer, nullable=False),  # 1 = may go into prompts
    Column("created_at", String(32), nullable=False),
    Index("ix_fingent_holdings_list", "user_id", "created_at"),
    **_opts,
)


class AccountError(ValueError):
    """The message is shown to the user as it is."""


def owner(claimed: Optional[str] = "") -> str:
    """The logged-in account. The claimed id counts only when login is switched off."""
    return current_user.get() or claimed or ""


def _iso(at: datetime) -> str:
    return at.isoformat(timespec="milliseconds")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT)
    return (
        f"scrypt${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"
    )


def check_password(password: str, stored: str) -> bool:
    salt = base64.b64decode(stored.split("$")[1])
    return hmac.compare_digest(hash_password(password, salt), stored)


# Checked when the name is unknown, so both failures take the same time.
_NOBODY = hash_password(secrets.token_hex(16))


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class LoginLimit:
    """After five wrong passwords for one name, that name has to wait a minute."""

    TRIES, WAIT_S = 5, 60

    def __init__(self) -> None:
        self._failed: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            recent = [t for t in self._failed.get(key, []) if now - t < self.WAIT_S]
            if recent:
                self._failed[key] = recent
            else:
                self._failed.pop(key, None)
            if len(recent) >= self.TRIES:
                raise AccountError("密码错误次数过多，请一分钟后再试")

    def fail(self, key: str) -> None:
        with self._lock:
            self._failed.setdefault(key, []).append(time.monotonic())

    def clear(self, key: str) -> None:
        with self._lock:
            self._failed.pop(key, None)


limit = LoginLimit()


class Accounts:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        _meta.create_all(engine)

    # ── login ──
    def register(self, username: str, password: str, previous: str = "") -> dict:
        """Create an account. `previous` is the random id this browser used before accounts
        existed: its chats move to the new account. Records nobody owns go to the first one."""
        name = username.strip()
        if not _NAME.fullmatch(name):
            raise AccountError("用户名要 2 到 32 个字，可以用中文、字母、数字、_ - .")
        if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
            raise AccountError("密码要 8 到 128 位")
        user = {"id": ID_PREFIX + uuid.uuid4().hex, "username": name}
        hashed = hash_password(password)
        adopt = [previous] if previous and not previous.startswith(ID_PREFIX) else []
        try:
            with self.engine.begin() as c:
                if not c.execute(select(func.count()).select_from(_users)).scalar():
                    adopt.append("")
                c.execute(
                    insert(_users).values(
                        **user,
                        name_key=name.lower(),
                        password=hashed,
                        created_at=_iso(_now()),
                    )
                )
                if adopt:
                    c.execute(
                        update(_records)
                        .where(_records.c.user_id.in_(adopt))
                        .values(user_id=user["id"])
                    )
        except IntegrityError as e:
            raise AccountError("这个用户名已经有人用了") from e
        return user

    def login(self, username: str, password: str) -> dict:
        key = username.strip().lower()
        limit.check(key)
        with self.engine.connect() as c:
            row = c.execute(select(_users).where(_users.c.name_key == key)).first()
        ok = check_password(password[:MAX_PASSWORD], row.password if row else _NOBODY)
        if row is None or not ok:
            limit.fail(key)
            raise AccountError("用户名或密码不对")
        limit.clear(key)
        return {"id": row.id, "username": row.username}

    def open_session(self, user_id: str) -> str:
        token, now = secrets.token_urlsafe(32), _now()
        with self.engine.begin() as c:
            c.execute(delete(_sessions).where(_sessions.c.expires_at < _iso(now)))
            c.execute(
                insert(_sessions).values(
                    token_hash=_digest(token),
                    user_id=user_id,
                    expires_at=_iso(now + timedelta(days=SESSION_DAYS)),
                )
            )
        return token

    def close_session(self, token: str) -> None:
        with self.engine.begin() as c:
            c.execute(delete(_sessions).where(_sessions.c.token_hash == _digest(token)))

    def user_of(self, token: str) -> Optional[dict]:
        query = (
            select(_users.c.id, _users.c.username)
            .join(_sessions, _sessions.c.user_id == _users.c.id)
            .where(
                _sessions.c.token_hash == _digest(token),
                _sessions.c.expires_at > _iso(_now()),
            )
        )
        with self.engine.connect() as c:
            row = c.execute(query).mappings().first()
        return dict(row) if row else None

    # ── holdings ──
    def holdings(self, user_id: str) -> list[dict]:
        columns = ("symbol", "name", "shares", "price_usd", "agent_sees")
        query = (
            select(*(_holdings.c[k] for k in columns))
            .where(_holdings.c.user_id == user_id)
            .order_by(_holdings.c.created_at, _holdings.c.symbol)
        )
        with self.engine.connect() as c:
            rows = [dict(r) for r in c.execute(query).mappings()]
        return [{**r, "agent_sees": bool(r["agent_sees"])} for r in rows]

    def save_holding(
        self,
        user_id: str,
        symbol: str,
        name: str,
        shares: Optional[float],
        price_usd: Optional[float] = None,
        agent_sees: bool = False,
    ) -> None:
        """Add a stock, or change the one that is already there."""
        mine = (_holdings.c.user_id == user_id) & (_holdings.c.symbol == symbol)
        values = {"shares": shares, "agent_sees": int(agent_sees)}
        if price_usd:
            values["price_usd"] = price_usd
        with self.engine.begin() as c:
            if c.execute(select(_holdings.c.symbol).where(mine)).first():
                c.execute(update(_holdings).where(mine).values(values))
                return
            count = select(func.count()).where(_holdings.c.user_id == user_id)
            if (c.execute(count).scalar() or 0) >= MAX_HOLDINGS:
                raise AccountError(f"最多添加 {MAX_HOLDINGS} 只股票")
            c.execute(
                insert(_holdings).values(
                    user_id=user_id,
                    symbol=symbol,
                    name=name[:120],
                    created_at=_iso(_now()),
                    **values,
                )
            )

    def update_prices(self, user_id: str, prices: dict[str, float]) -> None:
        with self.engine.begin() as c:
            for symbol, price in prices.items():
                c.execute(
                    update(_holdings)
                    .where(_holdings.c.user_id == user_id)
                    .where(_holdings.c.symbol == symbol)
                    .values(price_usd=price)
                )

    def remove_holding(self, user_id: str, symbol: str) -> bool:
        with self.engine.begin() as c:
            gone = c.execute(
                delete(_holdings).where(
                    _holdings.c.user_id == user_id, _holdings.c.symbol == symbol
                )
            )
        return bool(gone.rowcount)


def weights_of(rows: Sequence[dict]) -> dict[str, float]:
    """Share of the total value by symbol; 0 for stocks that are only watched."""
    value = {r["symbol"]: (r["shares"] or 0) * (r["price_usd"] or 0) for r in rows}
    total = sum(value.values())
    return {s: v / total if total else 0.0 for s, v in value.items()}


_lock = threading.Lock()
_current: Optional[Accounts] = None


def get_accounts() -> Accounts:
    """Follows the history database when the settings page changes it."""
    global _current
    engine = get_history().engine
    with _lock:
        if _current is None or _current.engine is not engine:
            _current = Accounts(engine)
        return _current
