"""skill → 子 agent（harness `SubAgent`）。

每个子 agent 是一个独立的 Pydantic AI Agent：
- 人格/分析协议 = SKILL.md 正文，直接作为 instructions（不再像 deepagents 那样让模型先 read_file）；
- 工具 = 该 skill 的 allowed-tools（各角色互不相同，主 agent 的工具不会传下去）；
- 输出只能是结构化 AgentVote（模型通过 Pydantic AI 的输出工具提交，字段经 schema 校验）。
  回了纯文本或字段不合法 → 框架带着错误让模型重试；重试用完仍不行 → 该任务按失败降级。
- SKILL.md 里给 LangGraph 版写的"只输出 JSON"段落在这里去掉（见 persona_for_structured_output），
  只保留各角色自己的仓位区间、理由写法、证据编号等要求。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic_ai import Agent, Tool
from pydantic_ai_harness.subagents import SubAgent

from LLM.agentic.schemas import AgentVote
from LLM.agentic.skill_store import skill_body
from LLM.agentic.tools import DEFAULT_TOOL_NAMES, tools_for
from LLM.skill_files import find_file, load_files

DEFAULT_TIMEOUT_S = 240.0

_OUTPUT_CONTRACT = (
    "\n\n---\n### 输出要求（覆盖上文中任何关于输出格式的说明）\n"
    "- 先用你的工具获取数据，不要编造数字。\n"
    "- 最终结论通过结构化输出提交：symbol / vote / target_position_pct(0-1) / confidence(0-1) / reason。\n"
    "- reason 写完整的分析理由；引用财报证据时保留 [E12] 这类编号。\n"
    "- 上文提到的其他字段（如 risk_metrics、position_sizing、sentiment_metrics）没有单独的位置，写进 reason。\n"
    "- 你只负责自己这个角色的任务，只分析任务指定的这一只股票。"
)

_FORMAT_HEADING = re.compile(r"^##\s.*(OUTPUT FORMAT|输出格式).*$", re.M)
# 只服务于"手写 JSON 文本"的行：结构化输出下不需要，留着反而会诱导模型绕过输出工具
_JSON_ONLY_LINES = [
    re.compile(p, re.I)
    for p in (
        r"You MUST output \*\*ONLY\*\* a valid JSON",
        r"^\s*USE THE LANGUAGE WHICH USER USED",
        r"^\s*\d+\.\s*\*\*decisions\*\*",
        r"^\s*\d+\.\s*\*\*portfolio_suggestion\*\*",
        r"^\s*\d+\.\s*\*\*Must be valid JSON\*\*",
        r"\*\*DO NOT\*\* write analysis outside the JSON",
    )
]
_JSON_BLOCK = re.compile(r"```json.*?```\n?", re.S)


def persona_for_structured_output(body: str) -> str:
    """去掉 SKILL.md 中"只输出 JSON 文本"的格式段落，保留角色自己的字段要求。

    SKILL.md 是 LangGraph 版和 agentic 版共用的，文件本身不改；这里只改拼进提示词的文本。
    """
    body = _JSON_BLOCK.sub("", body)
    body = _FORMAT_HEADING.sub(
        "## 结论字段要求（通过结构化输出提交，不要手写 JSON）", body
    )
    lines = [
        ln
        for ln in body.splitlines()
        if not any(rx.search(ln) for rx in _JSON_ONLY_LINES)
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def make_subagent(
    name: str,
    description: str,
    persona: str,
    tool_names: Sequence[str],
    model: Any,
    timeout_s: Optional[float] = DEFAULT_TIMEOUT_S,
    files: Optional[dict[str, str]] = None,
) -> SubAgent:
    tools = tools_for(tool_names)
    if files:

        def read_file(file_path: str) -> str:
            """打开这个角色附带的一份资料。"""
            return find_file(files, file_path)

        tools.append(Tool(read_file))
    agent = Agent(
        model,
        name=name,
        description=description,
        instructions=(
            f"You are the **{name}** agent of FinGent.\n\n"
            f"{persona_for_structured_output(persona)}{_OUTPUT_CONTRACT}"
        ),
        tools=tools,
        output_type=AgentVote,
        retries=2,
    )
    return SubAgent(
        agent,
        name=name,
        description=description,
        timeout_seconds=timeout_s,
        contain_errors=True,
    )


def subagent_from_skill(
    info: Any,
    model: Any,
    skills_dir: Optional[Path] = None,
    timeout_s: Optional[float] = DEFAULT_TIMEOUT_S,
) -> SubAgent:
    """从注册表的 AgentInfo 装配子 agent。allowed-tools 为空 = 全部金融工具（与注册表约定一致）。"""
    from LLM import registry
    from LLM.agentic.tools import known_tool_names

    root = Path(skills_dir) if skills_dir is not None else Path(registry.SKILLS_DIR)
    path = root / (info.skill_name or info.name) / "SKILL.md"
    persona = skill_body(path) if path.is_file() else info.description
    tool_names = list(info.allowed_tools) or known_tool_names()
    return make_subagent(
        info.name,
        info.description,
        persona,
        tool_names,
        model,
        timeout_s,
        load_files(path.parent),
    )


def adhoc_subagent(
    name: str,
    description: str,
    persona: Optional[str],
    tool_names: Optional[Sequence[str]],
    model: Any,
    timeout_s: Optional[float] = DEFAULT_TIMEOUT_S,
) -> SubAgent:
    """只凭名字 + 描述（可选人格/工具）临时创建的子 agent。"""
    persona = (persona or "").strip() or (
        f"## 身份\n{description}\n\n## 工作方式\n围绕你的职责使用工具取证，给出明确、可执行的结论。"
    )
    return make_subagent(
        name,
        description,
        persona,
        list(tool_names or DEFAULT_TOOL_NAMES),
        model,
        timeout_s,
    )
