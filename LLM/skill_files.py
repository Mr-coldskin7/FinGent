"""Text files that come with a skill, such as references/checklist.md.

The role sees only their names in its instructions and opens one with `read_file` when needed,
in both engines.
"""

from __future__ import annotations

import re
from pathlib import Path

TEXT_SUFFIXES = {".md", ".txt", ".json", ".yaml", ".yml", ".csv"}
SOURCE = "/skills/fingent/"


def clean_path(raw: str) -> str:
    """A relative path that stays inside the skill folder, or ValueError."""
    parts = raw.strip().split("/")
    if (
        len(raw) > 200
        or len(parts) > 6
        or any(
            not re.fullmatch(r"\w[\w\-. ()（）]*", p) or p.endswith((".", " "))
            for p in parts
        )
        or parts[-1].lower() == "skill.md"
        or Path(parts[-1]).suffix.lower() not in TEXT_SUFFIXES
    ):
        raise ValueError(f"文件名不能用：{raw[:80]}")
    return "/".join(parts)


def load_files(folder: Path) -> dict[str, str]:
    """Relative path -> text of everything beside SKILL.md."""
    out: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        try:
            name = clean_path(path.relative_to(folder).as_posix())
            if path.is_file() and not path.is_symlink():
                out[name] = path.read_text(encoding="utf-8")
        except (ValueError, OSError):  # not a text file of the skill
            continue
    return out


def find_file(files: dict[str, str], asked: str) -> str:
    """What `read_file` answers in the engine that has no virtual file system."""
    asked = asked.strip()
    if asked.startswith(SOURCE):
        asked = asked[len(SOURCE) :].partition("/")[2]
    asked = asked.removeprefix("./").lstrip("/")
    if asked in files:
        return files[asked]
    return f"没有这个文件：{asked}。可用的文件：{'、'.join(files)}"
