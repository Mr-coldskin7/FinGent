"""Reads skills from the user's computer (a folder, a SKILL.md or a zip) into role drafts.

Nothing is saved here: the studio form shows the draft and the user saves it. Scripts are never
run and not kept. Text files that come with a skill are, and the role can open them on demand.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import PurePosixPath
from typing import Any, Mapping

import yaml

from LLM import registry
from LLM.skill_files import TEXT_SUFFIXES, clean_path
from LLM.studio import (
    MAX_FILES,
    MAX_FILES_CHARS,
    MAX_INSTRUCTIONS,
    OUTPUT_HEADING,
    StudioError,
)

MAX_BYTES = 6_000_000
MAX_ENTRIES = 3000
MAX_SKILLS = 200
_KEY = re.compile(r"^(name|description|allowed-tools|tools):[ \t]*(.*)$")


def _unzip(data: bytes) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    left = MAX_BYTES
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            entries = [i for i in z.infolist() if not i.is_dir()]
            if len(entries) > MAX_ENTRIES:
                raise StudioError(f"压缩包里的文件超过 {MAX_ENTRIES} 个")
            for info in entries:
                if PurePosixPath(info.filename).suffix.lower() not in TEXT_SUFFIXES:
                    out[info.filename] = b""  # only its name is reported
                    continue
                with z.open(info) as f:  # the size in the header is not trusted
                    body = f.read(left + 1)
                left -= len(body)
                if left < 0:
                    raise StudioError("压缩包解开后太大，最多 6 MB 文字")
                out[info.filename] = body
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError) as e:
        raise StudioError("压缩包打不开，可能已损坏或加了密码") from e
    return out


def _split(text: str) -> tuple[dict[str, Any], str]:
    m = re.match(r"\s*---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)(.*)", text, re.S)
    if not m:
        return {}, text.strip()
    try:
        front = yaml.safe_load(m[1])
    except yaml.YAMLError:
        front = None
    if not isinstance(front, dict):
        # Many skills have an unquoted ": " in the description, which is not valid YAML.
        front = {
            k[1]: k[2].strip("\"'") for k in map(_KEY.match, m[1].split("\n")) if k
        }
    return front, m[2].strip()


def _tools(raw: Any) -> tuple[list[str], list[str]]:
    text = " ".join(map(str, raw)) if isinstance(raw, list) else str(raw or "")
    names = re.findall(r"[\w-]+", re.sub(r"\([^)]*\)", " ", text))
    known = [n for n in names if n in registry.TOOL_CATALOG]
    return list(dict.fromkeys(known)), [n for n in names if n not in known]


def _draft(root: str, main: str, files: Mapping[str, bytes]) -> dict[str, Any]:
    try:
        text = files[main].decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError as e:
        raise StudioError(f"{main} 不是 UTF-8 文本") from e
    front, body = _split(text)
    # A role exported from here: the voting format is added again on save.
    body = body.rsplit(OUTPUT_HEADING, 1)[0].strip()
    notes: list[str] = []
    if not body:
        raise StudioError(f"{main} 没有正文")
    if len(body) > MAX_INSTRUCTIONS:
        body = body[:MAX_INSTRUCTIONS]
        notes.append(f"正文太长，只保留了前 {MAX_INSTRUCTIONS} 个字")

    name = str(
        front.get("name") or PurePosixPath(root).name or PurePosixPath(main).stem
    )
    description = " ".join(str(front.get("description") or "").split())
    if len(description) > 300:
        description = description[:299] + "…"
        notes.append("说明太长，已截短")
    tools, unknown = _tools(front.get("allowed-tools") or front.get("tools"))
    if unknown:
        notes.append(f"这里没有这些工具，已去掉：{'、'.join(dict.fromkeys(unknown))}")

    kept: dict[str, str] = {}
    left_out: list[str] = []
    room = MAX_FILES_CHARS
    for path in sorted(files):
        inside = path.removeprefix(f"{root}/") if root else path
        if path == main or any(p.startswith(".") for p in inside.split("/")):
            continue
        try:
            inside = clean_path(inside)
            content = files[path].decode("utf-8-sig")
        except (ValueError, UnicodeDecodeError):
            left_out.append(inside)
            continue
        if not content.strip():
            continue
        if len(kept) >= MAX_FILES or len(content) > room or "\x00" in content:
            left_out.append(inside)
            continue
        room -= len(content)
        kept[inside] = content
    if left_out:
        more = f" 等 {len(left_out)} 个" if len(left_out) > 5 else ""
        notes.append(f"没有导入这些文件：{'、'.join(left_out[:5])}{more}")
    return {
        "display_name": " ".join(name.split())[:32],
        "description": description,
        "instructions": body,
        "tools": tools,
        "files": kept,
        "notes": notes,
    }


def read_skills(uploads: Mapping[str, bytes]) -> list[dict[str, Any]]:
    """Drafts of every skill found, in path order."""
    files: dict[str, bytes] = {}
    for path, data in uploads.items():
        path = path.replace("\\", "/").strip("/")
        if data[:4] == b"PK\x03\x04":
            files |= {k.replace("\\", "/"): v for k, v in _unzip(data).items()}
        else:
            files[path] = data
    files = {p: d for p, d in files.items() if not p.startswith("__MACOSX/")}
    mains = sorted(p for p in files if PurePosixPath(p).name.lower() == "skill.md")
    if not mains:
        single = [p for p in files if p.lower().endswith(".md")]
        if len(files) != 1 or not single:
            raise StudioError("没有找到 SKILL.md")
        mains = single
    if len(mains) > MAX_SKILLS:
        raise StudioError(f"一次最多读取 {MAX_SKILLS} 个 skill，请选小一点的文件夹")

    roots = {m: m.rpartition("/")[0] for m in mains}
    # A file belongs to the nearest skill folder above it.
    owned: dict[str, dict[str, bytes]] = {m: {} for m in mains}
    for path, data in files.items():
        above = [m for m, r in roots.items() if not r or path.startswith(f"{r}/")]
        if above:
            owned[max(above, key=lambda m: len(roots[m]))][path] = data
    out, broken = [], []
    for main in mains:
        try:
            out.append(_draft(roots[main], main, owned[main]))
        except StudioError as e:
            broken.append(str(e))
    if not out:
        raise StudioError("；".join(broken[:3]))
    return out
