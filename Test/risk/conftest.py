import pytest

from Risk import materials


@pytest.fixture(autouse=True)
def no_sec_requests(monkeypatch):
    """A consultation reads SEC statements; tests must not."""

    async def nothing(**_):
        return []

    monkeypatch.setattr(materials, "fetch_financial_events", nothing)
