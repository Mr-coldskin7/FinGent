"""自创角色落盘：格式、校验、覆盖保护。"""

import pytest

from LLM.agentic.skill_store import (
    SkillStoreError,
    read_frontmatter,
    save_skill,
    skill_body,
)


def test_save_writes_registry_compatible_skill(skills_dir):
    from LLM import registry

    path = save_skill(
        "macro-analyst",
        "宏观分析师：利率与流动性",
        "# Macro\nThink macro.",
        ["bocha_search"],
        skills_dir=skills_dir,
    )
    assert path == skills_dir / "macro-analyst" / "SKILL.md"
    front = read_frontmatter(path)
    assert front == {
        "name": "macro-analyst",
        "description": "宏观分析师：利率与流动性",
        "created-by": "agentic",
        "allowed-tools": "bocha_search",
    }
    assert skill_body(path) == "# Macro\nThink macro."
    # 与手写 skill 同一格式：注册表能直接发现
    info = registry.discover_skills()["macro-analyst"]
    assert info.allowed_tools == ["bocha_search"]


@pytest.mark.parametrize("name", ["", "A", "../etc", "has space", "x" * 50, "-lead"])
def test_invalid_names_rejected(skills_dir, name):
    with pytest.raises(SkillStoreError, match="不合法"):
        save_skill(name, "d", "p", [], skills_dir=skills_dir)
    assert sorted(p.name for p in skills_dir.iterdir()) == ["alpha", "beta", "risk"]


def test_unknown_tool_rejected(skills_dir):
    with pytest.raises(SkillStoreError, match="未知工具"):
        save_skill(
            "new-role", "d", "p", ["bocha_search", "shell_exec"], skills_dir=skills_dir
        )
    assert not (skills_dir / "new-role").exists()


def test_empty_description_or_persona_rejected(skills_dir):
    with pytest.raises(SkillStoreError):
        save_skill("new-role", " ", "p", [], skills_dir=skills_dir)
    with pytest.raises(SkillStoreError):
        save_skill("new-role", "d", " ", [], skills_dir=skills_dir)


def test_cannot_overwrite_human_written_skill(skills_dir):
    before = (skills_dir / "alpha" / "SKILL.md").read_text(encoding="utf-8")
    with pytest.raises(SkillStoreError, match="不能覆盖"):
        save_skill("alpha", "hijack", "evil", [], skills_dir=skills_dir)
    assert (skills_dir / "alpha" / "SKILL.md").read_text(encoding="utf-8") == before


def test_overwriting_own_skill_keeps_backup(skills_dir):
    path = save_skill("new-role", "v1", "persona v1", [], skills_dir=skills_dir)
    save_skill("new-role", "v2", "persona v2", ["bocha_search"], skills_dir=skills_dir)
    assert "persona v2" in path.read_text(encoding="utf-8")
    assert "persona v1" in path.with_suffix(".md.bak").read_text(encoding="utf-8")
