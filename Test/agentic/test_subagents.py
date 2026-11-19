"""skill → 子 agent：每个角色只带自己的工具。"""

from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.subagents import SubAgent

from LLM.agentic.schemas import AgentVote
from LLM.agentic.subagents import adhoc_subagent, subagent_from_skill
from LLM.agentic.tools import DEFAULT_TOOL_NAMES
from Test.agentic.conftest import first_instructions

VOTE = {
    "symbol": "NVDA",
    "vote": "BUY",
    "target_position_pct": 0.6,
    "confidence": 0.7,
    "reason": "r",
}


async def test_each_skill_gets_only_its_allowed_tools(skills_dir, tool_calls):
    from LLM import registry

    expected = {
        "alpha": ["get_stock_price", "get_stock_basic_info"],
        "beta": ["search_stock_news", "bocha_search"],
        "risk": ["calculate_var"],
    }
    for name, tools in expected.items():
        tool_calls.clear()
        sub = subagent_from_skill(
            registry.all_agents()[name], TestModel(custom_output_args=VOTE), skills_dir
        )
        assert isinstance(sub, SubAgent) and sub.resolved_name == name
        result = await sub.agent.run(
            "analyze NVDA"
        )  # TestModel 会把能看到的工具全调一遍
        assert sorted(tool_calls) == sorted(tools)
        assert isinstance(result.output, AgentVote) and result.output.vote == "BUY"


async def test_persona_comes_from_skill_body(skills_dir):
    from pydantic_ai import capture_run_messages

    from LLM import registry

    sub = subagent_from_skill(
        registry.all_agents()["alpha"],
        TestModel(call_tools=[], custom_output_args=VOTE),
        skills_dir,
    )
    with capture_run_messages() as messages:
        await sub.agent.run("go")
    instructions = first_instructions(messages)
    assert "You are the **alpha** agent" in instructions
    assert "Be alpha." in instructions
    assert "allowed-tools" not in instructions  # frontmatter 不进 prompt


async def test_adhoc_subagent_defaults(fake_tools, tool_calls):
    sub = adhoc_subagent(
        "macro", "宏观分析师", None, None, TestModel(custom_output_args=VOTE)
    )
    assert sub.description == "宏观分析师"
    await sub.agent.run("go")
    assert sorted(tool_calls) == sorted(DEFAULT_TOOL_NAMES)


async def test_adhoc_subagent_custom_tools_and_persona(fake_tools, tool_calls):
    from pydantic_ai import capture_run_messages

    sub = adhoc_subagent(
        "macro",
        "宏观分析师",
        "# 人格\n只看利率。",
        ["calculate_var"],
        TestModel(custom_output_args=VOTE),
    )
    with capture_run_messages() as messages:
        await sub.agent.run("go")
    assert tool_calls == ["calculate_var"]
    assert "只看利率。" in first_instructions(messages)


def test_persona_drops_json_text_format_but_keeps_role_rules():
    """内置 skill 的"只输出 JSON"段落被去掉；仓位区间、证据编号等角色要求保留。"""
    from LLM import registry
    from LLM.agentic.skill_store import skill_body
    from LLM.agentic.subagents import persona_for_structured_output

    for name in (
        "technical-nerd",
        "morefit",
        "risk-manager",
        "sentiment-analyzer",
        "tiktok-auntie",
    ):
        body = persona_for_structured_output(
            skill_body(registry.SKILLS_DIR / name / "SKILL.md")
        )
        assert "```json" not in body, name
        assert "valid JSON" not in body and "outside the JSON" not in body, name
        assert "通过结构化输出提交" in body, name
        assert "target_position_pct" in body, name  # 各角色的仓位区间还在
        assert all(v in body for v in ("STRONG_BUY", "REDUCE", "STRONG_SELL")), (
            name
        )  # 与 AgentVote 的六档一致
    risk = persona_for_structured_output(
        skill_body(registry.SKILLS_DIR / "risk-manager" / "SKILL.md")
    )
    assert '"REDUCE": If position is too large' in risk and "[E237]" in risk


def test_subagent_output_is_structured_only():
    from LLM.agentic.schemas import AgentVote
    from LLM.agentic.subagents import make_subagent

    sub = make_subagent("x", "d", "persona", [], TestModel())
    assert sub.agent.output_type is AgentVote
