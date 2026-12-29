"""Language the roles write in, per request.

Unset (evals, CLI, backtests) keeps the prompts exactly as they were. The API sets it from the
Accept-Language header, which the web page always sends.
"""

from __future__ import annotations

import contextvars
from typing import Optional

LANGUAGES = ("zh", "en")
_NOTES = {
    "zh": "\n\n所有说明文字（包括 reason）用简体中文书写；JSON 字段名、投票枚举值、股票代码和引用编号保持原样。",
    "en": "\n\nWrite every explanation, including `reason`, in English, whatever language the "
    "material or instructions above use. Keep JSON keys, vote values, tickers and citation "
    "ids unchanged.",
}

_language: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "fingent_language", default=None
)


def set_language(header: Optional[str]) -> None:
    """Take the first choice of an Accept-Language header; anything unknown is ignored."""
    first = (header or "").split(",")[0].split(";")[0].strip().lower()[:2]
    _language.set(first if first in LANGUAGES else None)


def language() -> Optional[str]:
    return _language.get()


def language_note() -> str:
    """Text to append to a prompt; empty when no language was asked for."""
    return _NOTES.get(_language.get() or "", "")
