from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """No waiting between tool calls or model retries, and no stray simulated date."""
    import asyncio

    real_sleep = asyncio.sleep

    async def no_sleep(seconds: float, *args: object) -> None:
        await real_sleep(0)

    monkeypatch.setattr("LLM.unified_stock_tools.asyncio.sleep", no_sleep)
    monkeypatch.delenv("FINGENT_SIMULATED_DATE", raising=False)
