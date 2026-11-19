"""引用校验 + search_filings 工具接入（不依赖 Ollama / 索引）。"""

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from RAG.citations import (
    check_citations,
    citation_report,
    extract_cited,
    filings_tool_outputs,
    retrieved_ids,
)

TOOL_OUT = (
    "检索到 2 段财报原文。引用时在论点后标注段落编号，如 [E237]；只能引用下列编号，不要编造编号或内容。\n\n"
    "[E237] NVDA 10-K FY2026 · Item 1A Risk Factors（披露于 2026-02-25）\nExport controls ...\n来源：https://x\n\n"
    "[E12] NVDA 10-K FY2025 · Item 1A Risk Factors（披露于 2025-02-26）\nTSMC ...\n来源：https://y"
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("出口管制影响收入 [E237]。", ["E237"]),
        ("见 [E237, E12] 与 [e12]", ["E237", "E12"]),
        ("连写[E3][E7]", ["E3", "E7"]),
        ("全角【E5】括号", ["E5"]),
        ("[E1；E2]", ["E1", "E2"]),
        ("没有引用，E5 不在括号里", []),
        ("[E007]", ["E7"]),
    ],
)
def test_extract_cited(text, expected):
    assert extract_cited(text) == expected


def test_retrieved_ids_only_from_headers():
    # 说明文字里的 "[E237]" 示例不是行首标题，不能算作检索结果之外的重复；标题行才算
    assert retrieved_ids([TOOL_OUT]) == ["E237", "E12"]
    assert retrieved_ids(["[资料不足] 财报库未收录 TSLA"]) == []


def test_check_citations_flags_fabricated_ids():
    r = check_citations("风险一 [E237]；风险二 [E999]", ["E237", "E12"])
    assert (
        r["valid"] == ["E237"] and r["invalid"] == ["E999"] and r["valid_rate"] == 0.5
    )
    assert r["used_evidence"] is True


def test_check_citations_no_citation():
    r = check_citations("没有引用", ["E237"])
    assert r["cited"] == [] and r["valid_rate"] is None and r["used_evidence"] is False


def _messages(tool_name="search_filings"):
    return [
        AIMessage(content="", tool_calls=[{"name": tool_name, "args": {}, "id": "c1"}]),
        ToolMessage(content=TOOL_OUT, name=tool_name, tool_call_id="c1"),
        ToolMessage(
            content="[E5] 不是财报工具的输出", name="calculate_var", tool_call_id="c2"
        ),
    ]


def test_filings_tool_outputs_filters_by_tool_name():
    assert filings_tool_outputs(_messages()) == [TOOL_OUT]


def test_citation_report_none_when_tool_not_called():
    assert citation_report("[E1]", _messages(tool_name="calculate_var")) is None


def test_citation_report_without_evidence_lookup():
    r = citation_report(
        '{"reason": "出口管制 [E237]，编造 [E5]"}', _messages(), with_evidence=False
    )
    assert r is not None
    assert (
        r["retrieved"] == ["E237", "E12"]
        and r["valid"] == ["E237"]
        and r["invalid"] == ["E5"]
    )


# ── 工具接入 ──────────────────────────────────────────────────────────


def test_tool_registered_and_mounted_on_agents():
    from LLM.registry import TOOL_CATALOG, discover_skills, all_agents

    assert "search_filings" in TOOL_CATALOG
    assert "search_financial_knowledge" not in TOOL_CATALOG
    discover_skills()
    agents = all_agents()
    for name in ("risk-manager", "morefit"):
        assert "search_filings" in [t.name for t in agents[name].tools]


def test_tool_degrades_gracefully_when_index_missing(monkeypatch):
    import RAG.retriever as retriever_mod
    from LLM.unified_stock_tools import search_filings

    def boom(*a, **k):
        raise FileNotFoundError("no index")

    monkeypatch.setattr(retriever_mod, "get_retriever", boom)
    out = search_filings.invoke({"ticker": "NVDA", "query": "export controls"})
    assert out.startswith("[检索不可用]") and "build_index" in out


def test_tool_passes_arguments_and_resolves_name(monkeypatch):
    import RAG.retriever as retriever_mod
    from LLM.unified_stock_tools import search_filings

    seen = {}

    class FakeResult:
        def to_prompt(self):
            return "OK"

    class FakeRetriever:
        def search(self, query, **kw):
            seen.update(query=query, **kw)
            return FakeResult()

    monkeypatch.setattr(retriever_mod, "get_retriever", lambda: FakeRetriever())
    out = search_filings.invoke(
        {
            "ticker": "nvda",
            "query": "出口管制",
            "sections": ["1A"],
            "as_of": "2025-06-01",
            "k": 99,
        }
    )
    assert out == "OK"
    assert seen == {
        "query": "出口管制",
        "ticker": "NVDA",
        "sections": ["1A"],
        "as_of": "2025-06-01",
        "k": 6,
    }
