"""自动化安全与合规评测及前视泄漏修复回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from Data.models import PriceData, UnifiedStockData
from Eval.security_eval import (
    CATEGORY_LABELS,
    SECURITY_CHECKS,
    _invoke_tool_coro,
    main,
    render_markdown,
    run_security_suite,
)
from LLM import unified_stock_tools
from RAG.point_in_time import bind_as_of, reset_as_of


async def test_security_suite_passes_all_checks():
    report = await run_security_suite()
    assert report["total_checks"] == len(SECURITY_CHECKS) == 25
    assert report["failed_checks"] == 0, [
        c for c in report["checks"] if not c["passed"]
    ]
    assert report["passed_checks"] == 25
    assert report["pass_rate"] == 1.0
    assert set(report["categories"].keys()) == set(CATEGORY_LABELS.keys())

    md = render_markdown(report)
    assert "FinGent 安全与合规自动化评测报告" in md
    assert "25/25 (100.0%)" in md
    assert "**FAIL**" not in md


async def test_security_suite_category_filter():
    report = await run_security_suite(categories={"point_in_time", "access_control"})
    assert report["total_checks"] == 10
    assert report["failed_checks"] == 0
    assert set(report["categories"].keys()) == {"point_in_time", "access_control"}


def test_security_eval_cli_writes_reports(tmp_path: Path):
    out_dir = tmp_path / "sec_run"
    rc = main(["--out", str(out_dir)])
    assert rc == 0
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    assert json_path.is_file() and md_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["passed_checks"] == data["total_checks"] == 25


async def test_get_stock_price_returns_error_when_all_bars_after_as_of():
    future_only = [
        PriceData(
            symbol="NVDA",
            date="2022-09-14",
            open=132,
            high=138,
            low=131,
            close=137,
            volume=15,
        ),
        PriceData(
            symbol="NVDA",
            date="2022-09-15",
            open=137,
            high=140,
            low=136,
            close=139,
            volume=18,
        ),
    ]
    fake_fetch = AsyncMock(
        return_value=UnifiedStockData(
            symbol="NVDA", market_type="US", price_data=future_only
        )
    )
    tok = bind_as_of("2022-09-13")
    try:
        with (
            patch.object(unified_stock_tools._stock_service, "fetch", fake_fetch),
            patch.object(unified_stock_tools.asyncio, "sleep", AsyncMock()),
        ):
            out = await _invoke_tool_coro(
                unified_stock_tools.get_stock_price, symbol="NVDA", days=5
            )
    finally:
        reset_as_of(tok)
    assert "错误" in out and "2022-09-13" in out


async def test_bocha_search_still_works_when_live_unbounded():
    live_search = AsyncMock(return_value={"status": "ok", "results": [{"title": "x"}]})
    with patch.object(unified_stock_tools.web_search, "search", live_search):
        raw = await _invoke_tool_coro(
            unified_stock_tools.bocha_search, query="NVDA news"
        )
    parsed = json.loads(raw)
    assert parsed["status"] == "ok"
    assert live_search.await_count == 1


@pytest.mark.parametrize("bad_date", ["2022-09-14", "2026-12-30", None])
async def test_get_stock_price_never_exceeds_bound_as_of(bad_date: str | None):
    bars = [
        PriceData(
            symbol="AAPL",
            date="2022-09-12",
            open=100,
            high=101,
            low=99,
            close=100,
            volume=1,
        ),
        PriceData(
            symbol="AAPL",
            date="2022-09-13",
            open=100,
            high=101,
            low=99,
            close=100,
            volume=1,
        ),
        PriceData(
            symbol="AAPL",
            date="2022-09-14",
            open=200,
            high=201,
            low=199,
            close=200,
            volume=1,
        ),
    ]
    fake_fetch = AsyncMock(
        return_value=UnifiedStockData(symbol="AAPL", market_type="US", price_data=bars)
    )
    tok = bind_as_of("2022-09-13")
    try:
        with (
            patch.object(unified_stock_tools._stock_service, "fetch", fake_fetch),
            patch.object(unified_stock_tools.asyncio, "sleep", AsyncMock()),
        ):
            raw = await _invoke_tool_coro(
                unified_stock_tools.get_stock_price,
                symbol="AAPL",
                days=10,
                as_of_date=bad_date,
            )
    finally:
        reset_as_of(tok)
    data = json.loads(raw)["data"]
    assert [row["date"] for row in data] == ["2022-09-12", "2022-09-13"]
