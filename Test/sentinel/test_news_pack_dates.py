"""One record without a date must not lose the rest of an offline news pack."""

import json
from datetime import date

import pytest

from Sentinel.news_monitor import load_news_events_from_file


@pytest.mark.parametrize("bad_date", [{}, {"published_at": "soon"}])
def test_undated_records_are_skipped_not_fatal(tmp_path, caplog, bad_date):
    pack = tmp_path / "news.json"
    pack.write_text(
        json.dumps(
            [
                {"symbol": "AMD", "title": "AMD bankruptcy", **bad_date},
                {
                    "symbol": "NVDA",
                    "title": "NVDA faces fraud investigation",
                    "published_at": "2026-12-10T10:00:00+08:00",
                },
            ]
        ),
        encoding="utf-8",
    )

    events = load_news_events_from_file(pack, target_day=date(2026, 12, 10))

    assert [e.symbol for e in events] == ["NVDA"]
    assert "AMD" in caplog.text
