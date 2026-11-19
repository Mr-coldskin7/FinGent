"""把主 agent 自创的子 agent（人格 + 工具白名单）落盘为 skill。

落盘格式与手写的 LLM/skills/<name>/SKILL.md 完全一致，所以：
- 下次运行（以及 LangGraph 版、前端角色管理）都能直接发现并复用这个角色；
- 人可以打开文件审阅/修改模型写的人格。

安全边界：只能写 skills 目录下的 <slug>/SKILL.md；工具必须在白名单目录里；
不能覆盖人写的 skill（只允许覆盖带 `created-by: agentic` 标记的，且先备份 .bak）。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence

import yaml

CREATED_BY = "agentic"
_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,39}$")
MAX_PERSONA_CHARS = 8000


class SkillStoreError(ValueError):
    """名字非法 / 工具未知 / 试图覆盖人写的 skill"""


def _skills_dir(skills_dir: Optional[Path]) -> Path:
    if skills_dir is not None:
        return Path(skills_dir)
    from LLM import registry

    return Path(registry.SKILLS_DIR)


def validate_name(name: str) -> str:
    name = (name or "").strip().lower()
    if not _SLUG.match(name):
        raise SkillStoreError(
            f"角色名 {name!r} 不合法：只能用小写字母/数字/连字符，2-40 个字符，如 macro-analyst"
        )
    return name


def read_frontmatter(path: Path) -> dict:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8").split("---", 2)[1]) or {}
    except Exception:
        return {}


def skill_body(path: Path) -> str:
    """SKILL.md 去掉 frontmatter 后的正文（人格 / 分析协议）。"""
    text = path.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    return (
        parts[2] if len(parts) == 3 and text.lstrip().startswith("---") else text
    ).strip()


def save_skill(
    name: str,
    description: str,
    persona: str,
    tools: Sequence[str],
    skills_dir: Optional[Path] = None,
    known_tools: Optional[Sequence[str]] = None,
    refresh_registry: bool = True,
) -> Path:
    """写入 <skills_dir>/<name>/SKILL.md 并（默认）刷新注册表。返回文件路径。"""
    name = validate_name(name)
    description = " ".join((description or "").split())
    persona = (persona or "").strip()
    if not description:
        raise SkillStoreError("description 不能为空")
    if not persona:
        raise SkillStoreError("persona 不能为空")
    if len(persona) > MAX_PERSONA_CHARS:
        raise SkillStoreError(f"persona 过长（>{MAX_PERSONA_CHARS} 字符）")

    tools = list(dict.fromkeys(tools))
    if known_tools is None:
        from LLM.agentic.tools import known_tool_names

        known_tools = known_tool_names()
    unknown: List[str] = [t for t in tools if t not in known_tools]
    if unknown:
        raise SkillStoreError(f"未知工具: {unknown}（可选: {list(known_tools)}）")

    root = _skills_dir(skills_dir)
    path = root / name / "SKILL.md"
    if path.exists():
        if read_frontmatter(path).get("created-by") != CREATED_BY:
            raise SkillStoreError(
                f"角色 {name} 已存在且不是 agent 自创的，不能覆盖；请换一个名字"
            )
        path.with_suffix(".md.bak").write_text(
            path.read_text(encoding="utf-8"), encoding="utf-8"
        )

    front = yaml.safe_dump(
        {
            "name": name,
            "description": description,
            "created-by": CREATED_BY,
            "allowed-tools": " ".join(tools),
        },
        allow_unicode=True,
        sort_keys=False,
        width=1000,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{front}---\n\n{persona}\n", encoding="utf-8")

    if refresh_registry and skills_dir is None:
        from LLM import registry

        registry.discover_skills()
    return path
