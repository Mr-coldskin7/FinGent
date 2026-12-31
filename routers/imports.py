"""Import tables from the person's own computer: check first, then save.

The file is sent as the plain request body, so no form parser is needed.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from Data.accounts import MAX_HOLDINGS, AccountError, get_accounts, owner
from Data.find_symbol import find_symbol
from Data.positions import quotes_of
from Sentinel.aml_alerts import sync_aml_alerts
from Sentinel.imports import (
    KINDS,
    MAX_BYTES,
    ImportStore,
    Kind,
    Table,
    TableError,
    read_table,
    template,
)
from Sentinel.runner import default_rule_analyzer
from Sentinel.watch_companies import check_companies

router = APIRouter(prefix="/api/v1/imports", tags=["imports"])
_checking: set[str] = set()


async def _body(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"文件超过 {MAX_BYTES // 1_000_000} MB")
    return bytes(data)


async def _read(request: Request, filename: str, kind: Kind | None) -> Table:
    data = await _body(request)
    try:
        return await asyncio.to_thread(read_table, filename, data, kind)
    except TableError as e:
        raise HTTPException(400, str(e)) from e


def _summary(table: Table) -> dict[str, Any]:
    title, columns = KINDS[table.kind]
    return {
        "success": True,
        "kind": table.kind,
        "kind_label": title,
        "count": len(table.rows),
        "skipped": table.skipped,
        "errors": table.errors,
        "ignored_columns": table.ignored_columns,
        "columns": [{"name": c.name, "title": c.title} for c in columns],
        "sample": table.rows[:5],
    }


@router.get("")
def list_imports():
    return {
        "success": True,
        "files": ImportStore(owner()).files(),
        "kinds": [{"id": k, "label": v[0]} for k, v in KINDS.items()],
    }


@router.get("/template/{kind}")
def get_template(kind: Kind):
    return Response(
        template(kind),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{kind}.csv"'},
    )


@router.post("/preview")
async def preview(
    request: Request,
    filename: str = Query(min_length=1, max_length=200),
    kind: Kind | None = None,
):
    """What would be imported. Nothing is saved."""
    return _summary(await _read(request, filename, kind))


@router.post("")
async def add_import(
    request: Request,
    filename: str = Query(min_length=1, max_length=200),
    kind: Kind | None = None,
):
    user, table = owner(), await _read(request, filename, kind)
    out = _summary(table)
    if table.kind == "holdings":
        saved, lost = await _save_holdings(user, table.rows)
        return {**out, "count": saved, "not_found": lost, "new_alerts": 0}

    def save() -> int:
        before = len(sync_aml_alerts(user))
        try:
            ImportStore(user).add(table.kind, filename, table.rows)
        except TableError as e:
            raise HTTPException(400, str(e)) from e
        return max(0, len(sync_aml_alerts(user)) - before)

    return {**out, "new_alerts": await asyncio.to_thread(save)}


async def _save_holdings(
    user: str, rows: list[dict[str, Any]]
) -> tuple[int, list[str]]:
    """Into the person's own list of holdings; whether agents may see a stock is kept."""
    if not user:
        raise HTTPException(400, "登录后才能导入持仓")
    accounts = get_accounts()
    old = {r["symbol"]: r for r in await asyncio.to_thread(accounts.holdings, user)}
    found = await asyncio.to_thread(
        lambda: [(r, find_symbol(r["symbol"])) for r in rows[:MAX_HOLDINGS]]
    )
    quotes = await quotes_of([f[0] for _, f in found if f])
    lost = [r["symbol"] for r in rows[MAX_HOLDINGS:]]
    saved = 0
    for row, hit in found:
        quote = quotes.get(hit[0]) if hit else None
        if hit is None or quote is None:
            lost.append(row["symbol"])
            continue
        symbol, name = hit
        try:
            await asyncio.to_thread(
                accounts.save_holding,
                user,
                symbol,
                name or row["name"] or quote["name"],
                row["shares"],
                quote["price_usd"],
                bool(old.get(symbol, {}).get("agent_sees")),
            )
            saved += 1
        except AccountError:  # the list is full
            lost.append(row["symbol"])
    return saved, lost


@router.delete("/{import_id}")
def remove_import(import_id: str):
    user = owner()
    if not ImportStore(user).remove(import_id):
        raise HTTPException(404, "没有找到这份文件")
    sync_aml_alerts(user)
    return {"success": True}


@router.post("/companies/check")
async def check_now():
    """Look for news, filings and statements of the imported companies right away."""
    user = owner()
    if user in _checking:
        raise HTTPException(429, "正在检查，请稍候")
    _checking.add(user)
    try:
        new, failed = await check_companies(user, default_rule_analyzer)
    finally:
        _checking.discard(user)
    return {"success": True, "new_alerts": new, "failed": failed}
