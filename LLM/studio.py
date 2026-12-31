"""Storage behind the agent studio: role profiles, user-made roles and saved workflows.

A user-made role is an ordinary skill file, so everything that works with skills works with
it. Profiles (name, colour, avatar) and workflows are user data under memory/studio.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import secrets
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from LLM import registry
from LLM.skill_files import SOURCE, clean_path, load_files
from LLM.workflow import SOURCE_PREFIX, Workflow

STUDIO_DIR = Path(__file__).resolve().parent.parent / "memory" / "studio"
MAX_AVATAR_BYTES = 300_000
MAX_INSTRUCTIONS = 40_000
MAX_FILES, MAX_FILES_CHARS = 60, 1_000_000
_IMAGE = re.compile(r"data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)")
_MAGIC = {"png": b"\x89PNG", "jpeg": b"\xff\xd8\xff", "webp": b"RIFF"}
_lock = threading.RLock()

# Everything after this heading is generated; the part before it is what the user wrote.
OUTPUT_HEADING = "## 输出格式（STRICT JSON，只有 JSON 本身）"
_OUTPUT = f"""{OUTPUT_HEADING}
```json
{{
  "decisions": [
    {{
      "symbol": "<分析的股票代码>",
      "vote": "HOLD",
      "reason": "具体理由，引用工具返回的真实数据",
      "target_position_pct": 0.10,
      "confidence": 0.60
    }}
  ],
  "portfolio_suggestion": "optional"
}}
```
- vote ∈ STRONG_BUY | BUY | HOLD | REDUCE | SELL | STRONG_SELL
- target_position_pct：0 到 0.30；SELL 与 STRONG_SELL 为 0
- confidence：0 到 1
- 数据不足时投 HOLD 并在 reason 中说明，不得编造数据。
"""


class StudioError(ValueError):
    """A request the user can fix; the message is shown as is."""


class Profile(BaseModel):
    display_name: str = Field(default="", max_length=32)
    color: str = Field(default="", pattern=r"^(#[0-9a-fA-F]{6})?$")
    avatar: str = Field(
        default="", description="小机器人（bot:…），或 png/jpeg/webp 的 data URL"
    )

    @field_validator("display_name")
    @classmethod
    def _name(cls, v: str) -> str:
        return " ".join(v.split())

    @field_validator("avatar")
    @classmethod
    def _avatar(cls, v: str) -> str:
        v = v.strip()
        if not v.startswith("data:"):
            if len(v) > 12 or re.search(r"[<>&\s]", v):
                raise ValueError("头像格式不正确")
            return v
        m = _IMAGE.fullmatch(v)
        if not m:
            raise ValueError("头像图片只支持 PNG、JPEG、WebP")
        try:
            raw = base64.b64decode(m[2], validate=True)
        except binascii.Error as e:
            raise ValueError("头像图片已损坏") from e
        if len(raw) > MAX_AVATAR_BYTES:
            raise ValueError(f"头像图片不能超过 {MAX_AVATAR_BYTES // 1000} KB")
        if not raw.startswith(_MAGIC[m[1]]):
            raise ValueError("头像图片的内容与格式不符")
        return v


class AgentSpec(Profile):
    """A role made in the studio."""

    display_name: str = Field(min_length=1, max_length=32)
    description: str = Field(min_length=1, max_length=300)
    instructions: str = Field(min_length=1, max_length=MAX_INSTRUCTIONS)
    tools: list[str] = Field(default_factory=list, description="空 = 全部工具")
    default_vote: bool = False
    files: dict[str, str] = Field(
        default_factory=dict, max_length=MAX_FILES, description="附带的文字资料"
    )

    @field_validator("files")
    @classmethod
    def _files(cls, v: dict[str, str]) -> dict[str, str]:
        if sum(map(len, v.values())) > MAX_FILES_CHARS:
            raise ValueError("附带的文件太大")
        out = {clean_path(k): text for k, text in v.items()}
        # "a" cannot be a file and a folder, and some disks ignore upper and lower case.
        names = [k.lower() for k in out]
        folders = {
            k.rsplit("/", i)[0] for k in names for i in range(1, k.count("/") + 1)
        }
        if len(set(names)) < len(names) or folders & set(names):
            raise ValueError("附带的文件有重名")
        return out

    @field_validator("description", "instructions")
    @classmethod
    def _text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("不能为空")
        return v.strip()

    @field_validator("tools")
    @classmethod
    def _tools(cls, v: list[str]) -> list[str]:
        if unknown := [t for t in v if t not in registry.TOOL_CATALOG]:
            raise ValueError(f"未知工具：{'、'.join(unknown)}")
        return list(dict.fromkeys(v))

    def profile(self) -> Profile:
        return Profile(
            display_name=self.display_name, color=self.color, avatar=self.avatar
        )


class Node(BaseModel):
    agent: str
    x: float = Field(default=0, allow_inf_nan=False)
    y: float = Field(default=0, allow_inf_nan=False)


class WorkflowSpec(BaseModel):
    name: str = Field(min_length=1, max_length=30)
    nodes: list[Node]
    edges: list[tuple[str, str]] = Field(default_factory=list)
    # "risk": made for the risk centre, which uses it for its consultations
    mode: Literal["chat", "risk"] = "chat"

    @model_validator(mode="after")
    def _check(self) -> WorkflowSpec:
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("请填写工作流名称")
        self.edges = list(dict.fromkeys(self.edges))
        Workflow.from_canvas([n.agent for n in self.nodes], self.edges)
        return self


# ── files ────────────────────────────────────────────────────────


def _read(name: str) -> dict[str, Any]:
    path = STUDIO_DIR / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as e:
        # Never treat a damaged file as empty: the next save would wipe it.
        raise StudioError(f"{path.name} 已损坏，请先修复或移走该文件") from e
    if not isinstance(data, dict):
        raise StudioError(f"{path.name} 格式不正确，请先修复或移走该文件")
    return data


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write(name: str, data: dict[str, Any]) -> None:
    _write_text(STUDIO_DIR / name, json.dumps(data, ensure_ascii=False, indent=1))


# ── profiles ─────────────────────────────────────────────────────


def profiles() -> dict[str, dict[str, Any]]:
    return _read("profiles.json")


def display_name(agent: str) -> str:
    """The user's name for a role, or "". Labels must never break an analysis."""
    try:
        return str((profiles().get(agent) or {}).get("display_name") or "")
    except (StudioError, OSError):
        return ""


def save_profile(agent: str, profile: Profile) -> None:
    if agent not in registry.all_agents():
        raise StudioError(f"角色不存在：{agent}")
    with _lock:
        data = profiles()
        data[agent] = profile.model_dump()
        _write("profiles.json", data)


# ── user-made roles ──────────────────────────────────────────────


def _skill_path(agent: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", agent):
        raise StudioError(f"非法角色标识：{agent}")
    return registry.SKILLS_DIR / agent / "SKILL.md"


def _split(text: str) -> tuple[dict[str, Any], str]:
    _, front, body = text.split("---", 2)
    return yaml.safe_load(front) or {}, body.strip()


def is_custom(agent: str) -> bool:
    try:
        front, _ = _split(_skill_path(agent).read_text(encoding="utf-8"))
        return (front.get("metadata") or {}).get("origin") == "studio"
    except (OSError, ValueError, AttributeError, yaml.YAMLError):
        return False


def _render(agent: str, spec: AgentSpec) -> str:
    front: dict[str, Any] = {
        "name": agent,
        "description": f"{spec.display_name}：{spec.description}",
        "metadata": {"origin": "studio"},
        "default-vote": spec.default_vote,
    }
    if spec.tools:
        front["allowed-tools"] = " ".join(spec.tools)
    head = yaml.safe_dump(front, allow_unicode=True, sort_keys=False, width=10_000)
    extra = ""
    if spec.files:
        names = "\n".join(f"- `{SOURCE}{agent}/{p}`" for p in sorted(spec.files))
        extra = f"\n## 附带的资料\n需要时用 read_file 打开，不要猜测内容。\n{names}\n"
    return f"---\n{head}---\n\n{spec.instructions}\n\n{_OUTPUT}{extra}"


def agent_spec(agent: str) -> dict[str, Any]:
    """What the studio form shows. Built-in roles are readable too, as a starting point."""
    info = registry.all_agents().get(agent)
    if info is None:
        raise StudioError(f"角色不存在：{agent}")
    profile = Profile.model_validate(profiles().get(agent) or {})
    try:
        _, body = _split(_skill_path(agent).read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        body = ""
    description = info.description
    if is_custom(agent):
        body = body.rsplit(OUTPUT_HEADING, 1)[0].strip()
        description = description.removeprefix(f"{profile.display_name}：")
    return {
        **profile.model_dump(),
        "name": agent,
        "custom": is_custom(agent),
        "description": description,
        "instructions": body,
        "tools": list(info.allowed_tools),
        "default_vote": info.default_vote,
        "files": load_files(_skill_path(agent).parent) if is_custom(agent) else {},
    }


def save_agent(spec: AgentSpec, agent: str | None = None) -> str:
    """Create a role, or update one made in the studio. Returns its id."""
    with _lock:
        if agent is None:
            agent = f"custom-{secrets.token_hex(4)}"
        elif not is_custom(agent):
            raise StudioError("内置角色只能修改名称、颜色和头像；可以复制成新角色再改")
        folder = _skill_path(agent).parent
        for name in load_files(folder).keys() - spec.files.keys():
            (folder / name).unlink()
        for name, text in spec.files.items():
            _write_text(folder / name, text)
        _write_text(_skill_path(agent), _render(agent, spec))
        registry.discover_skills()
        save_profile(agent, spec.profile())
        return agent


def delete_agent(agent: str) -> None:
    with _lock:
        if not is_custom(agent):
            raise StudioError("只能删除自己创建的角色")
        used = [
            w["name"]
            for w in list_workflows()
            if any(n["agent"] == agent for n in w["nodes"])
        ]
        if used:
            raise StudioError(f"这个角色还在工作流里使用：{'、'.join(used)}")
        shutil.rmtree(_skill_path(agent).parent)
        registry.unregister_agent(agent)
        data = profiles()
        if data.pop(agent, None) is not None:
            _write("profiles.json", data)


# ── workflows ────────────────────────────────────────────────────


def list_workflows() -> list[dict[str, Any]]:
    data = _read("workflows.json")
    return sorted(data.values(), key=lambda w: w["updated_at"], reverse=True)


def save_workflow(spec: WorkflowSpec, workflow_id: str | None = None) -> dict[str, Any]:
    known = registry.all_agents()
    if unknown := [
        n.agent
        for n in spec.nodes
        if n.agent not in known and not n.agent.startswith(SOURCE_PREFIX)
    ]:
        raise StudioError(f"角色不存在：{'、'.join(unknown)}")
    with _lock:
        data = _read("workflows.json")
        if workflow_id is not None and workflow_id not in data:
            raise StudioError("工作流不存在，可能已被删除")
        if any(w["name"] == spec.name and k != workflow_id for k, w in data.items()):
            raise StudioError(f"已有同名工作流：{spec.name}")
        workflow_id = workflow_id or f"wf_{secrets.token_hex(4)}"
        data[workflow_id] = {
            "id": workflow_id,
            **spec.model_dump(mode="json"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _write("workflows.json", data)
        return data[workflow_id]


def delete_workflow(workflow_id: str) -> None:
    with _lock:
        data = _read("workflows.json")
        if data.pop(workflow_id, None) is None:
            raise StudioError("工作流不存在，可能已被删除")
        _write("workflows.json", data)
