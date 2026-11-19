"""RAG 回归测试：回测时点强制、索引重建的原子性、引用编号稳定性、章节归一化、语料合并。"""

import asyncio
import os

import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("chromadb")

from RAG.build_index import build_index, index_dir  # noqa: E402
from RAG.point_in_time import as_of_from_input, bind_as_of, effective_as_of, reset_as_of  # noqa: E402
from RAG.retriever import FilingsRetriever, normalize_sections  # noqa: E402
from RAG.sec_corpus import merge_sections  # noqa: E402
from Test.test_rag_retriever import HashEmbedding, _para, _section  # noqa: E402

BASE = [
    _section(
        "NVDA", "n-25", "1A", "2025-02-26", _para("export controls china data center")
    ),
    _section(
        "MSFT", "m-25", "1A", "2025-07-30", _para("cloud azure competition regulation")
    ),
]
EARLIER_SORTING = _section(
    "AMZN", "a-25", "1A", "2025-02-07", _para("retail logistics aws fulfillment")
)


def _build(sections, d, emb=None):
    return build_index(
        sections,
        chunk_size=128,
        chunk_overlap=16,
        embed_model=emb or HashEmbedding(model_name="hash-test"),
        storage_dir=d,
    )


def _retriever(d):
    return FilingsRetriever(
        chunk_size=128,
        storage_dir=d,
        embed_model=HashEmbedding(model_name="hash-test"),
        min_score=0.1,
    )


# ── 索引重建 ─────────────────────────────────────────────────────────


class _BrokenEmbedding(HashEmbedding):
    def _get_text_embedding(self, text):
        raise ConnectionError("ollama down")

    def _get_text_embeddings(self, texts):
        raise ConnectionError("ollama down")

    async def _aget_text_embedding(self, text):
        raise ConnectionError("ollama down")

    async def _aget_text_embeddings(self, texts):
        raise ConnectionError("ollama down")


def test_failed_rebuild_keeps_existing_index(tmp_path):
    _build(BASE, tmp_path)
    with pytest.raises(ConnectionError):
        _build(BASE, tmp_path, emb=_BrokenEmbedding(model_name="hash-test"))
    res = _retriever(tmp_path).search("export controls", ticker="NVDA", k=2)
    assert res.status == "ok"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("c128")) == [
        "c128"
    ]


def test_rebuild_removes_previous_collection(tmp_path):
    import chromadb

    first = _build(BASE, tmp_path)
    second = _build(BASE, tmp_path)
    names = {
        c.name
        for c in chromadb.PersistentClient(
            path=str(tmp_path / "chroma")
        ).list_collections()
    }
    assert second["collection"] in names and first["collection"] not in names


def test_get_retriever_reloads_when_manifest_changes(tmp_path, monkeypatch):
    import RAG.retriever as mod

    built = []

    class Fake:
        def __init__(self, chunk_size):
            built.append(chunk_size)

    (tmp_path / "c7").mkdir()
    manifest = tmp_path / "c7" / "manifest.json"
    manifest.write_text("{}")
    os.utime(manifest, ns=(1, 1))
    monkeypatch.setattr(mod, "FilingsRetriever", Fake)
    monkeypatch.setattr(mod, "index_dir", lambda c: tmp_path / f"c{c}")
    monkeypatch.setattr(mod, "_retrievers", {})
    a = mod.get_retriever(7)
    assert mod.get_retriever(7) is a and len(built) == 1
    os.utime(manifest, ns=(2, 2))
    assert mod.get_retriever(7) is not a and len(built) == 2


# ── 引用编号 ─────────────────────────────────────────────────────────


def test_cite_ids_survive_corpus_growth(tmp_path):
    _build(BASE, tmp_path)
    before = dict(_retriever(tmp_path).cite_ids)
    _build(
        [EARLIER_SORTING, *BASE], tmp_path
    )  # AMZN 排序靠前，位置序号会让其它节点全部错位
    r = _retriever(tmp_path)
    assert {k: r.cite_ids[k] for k in before} == before
    new = [v for k, v in r.cite_ids.items() if k not in before]
    assert new and min(int(v[1:]) for v in new) > max(
        int(v[1:]) for v in before.values()
    )
    some_node, some_id = next(iter(before.items()))
    evidence = r.get_evidence(some_id)
    assert evidence is not None and evidence.node_id == some_node


def test_ids_of_removed_nodes_are_not_reused(tmp_path):
    _build([EARLIER_SORTING, *BASE], tmp_path)
    before = dict(_retriever(tmp_path).cite_ids)
    _build(BASE, tmp_path)
    _build(
        [*BASE, _section("TSLA", "t-25", "1A", "2025-01-30", _para("vehicle battery"))],
        tmp_path,
    )
    r = _retriever(tmp_path)
    removed = [v for k, v in before.items() if k.startswith("AMZN")]
    assert removed and all(r.get_evidence(v) is None for v in removed)
    tsla = [v for k, v in r.cite_ids.items() if k.startswith("TSLA")]
    assert not set(tsla) & set(before.values())


def test_legacy_index_without_registry_keeps_positional_ids(tmp_path):
    """升级前建的索引没有编号表：必须沿用排序序号，已保存的评测产物才不失效。"""
    _build(BASE, tmp_path)
    (index_dir(128, tmp_path) / "cite_ids.json").unlink()
    r = _retriever(tmp_path)
    expected = {n: f"E{i}" for i, n in enumerate(sorted(x.node_id for x in r.nodes), 1)}
    assert r.cite_ids == expected
    (index_dir(128, tmp_path) / "cite_ids.json").unlink(missing_ok=True)
    _build([EARLIER_SORTING, *BASE], tmp_path)
    r2 = _retriever(tmp_path)
    assert {k: r2.cite_ids[k] for k in expected} == expected


# ── 章节归一化 ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw,want",
    [
        (["1A"], ["1A"]),
        (["Item 1A."], ["1A"]),
        (["item1a"], ["1A"]),
        (["1A Risk Factors"], ["1A"]),
        (["Risk Factors"], ["1A"]),
        (["ITEM 1. BUSINESS"], ["1"]),
        (["Item 7"], ["7"]),
        (["MD&A"], ["7"]),
        (["1A", "Item 1A", "7"], ["1A", "7"]),
    ],
)
def test_normalize_sections(raw, want):
    assert normalize_sections(raw) == want


@pytest.mark.parametrize("raw", ["7A", "Item 1B", "Item 8", "whatever"])
def test_unindexed_sections_are_rejected(raw):
    with pytest.raises(ValueError, match="1A"):
        normalize_sections([raw])


def test_tool_reports_bad_section_as_argument_error(monkeypatch):
    import RAG.retriever as mod
    from LLM.unified_stock_tools import search_filings

    class R:
        def search(self, query, **kw):
            normalize_sections(kw["sections"])

    monkeypatch.setattr(mod, "get_retriever", lambda: R())
    out = search_filings.invoke({"ticker": "NVDA", "query": "x", "sections": ["7A"]})
    assert out.startswith("[参数错误]") and "资料不足" not in out


# ── 语料合并 ─────────────────────────────────────────────────────────


def test_merge_keeps_other_tickers_and_replaces_same_doc():
    old_nvda = _section("NVDA", "n-25", "1A", "2025-02-26", "old")
    new_nvda = _section("NVDA", "n-25", "1A", "2025-02-26", "new")
    amzn = _section("AMZN", "a-25", "1A", "2025-02-07", "amzn")
    tsla = _section("TSLA", "t-25", "1A", "2025-01-30", "tsla")
    merged = merge_sections([old_nvda, amzn], [new_nvda, tsla])
    assert [s.doc_id for s in merged] == [old_nvda.doc_id, amzn.doc_id, tsla.doc_id]
    assert merged[0].text == "new"


# ── 回测时点 ─────────────────────────────────────────────────────────

BT_INPUT = (
    "backtest\nsymbol=NVDA\ndate=2024-01-15\nclose_price=500.0\nportfolio_context={}"
)


def test_as_of_from_input():
    assert as_of_from_input(BT_INPUT) == "2024-01-15"
    assert as_of_from_input("分析一下 NVDA，date=2024-01-15") is None
    assert as_of_from_input("") is None


@pytest.mark.parametrize(
    "requested,want",
    [
        (None, "2024-01-15"),
        ("", "2024-01-15"),
        ("2026-01-01", "2024-01-15"),
        ("2023-06-01", "2023-06-01"),
        ("latest", "2024-01-15"),
    ],
)
def test_effective_as_of_in_backtest(requested, want):
    token = bind_as_of("2024-01-15")
    try:
        assert effective_as_of(requested) == want
    finally:
        reset_as_of(token)


def test_effective_as_of_live_keeps_request():
    assert effective_as_of(None) is None
    assert effective_as_of("2025-01-01") == "2025-01-01"


def _capture_search(monkeypatch):
    import RAG.retriever as mod

    seen = {}

    class Res:
        def to_prompt(self):
            return "OK"

    class R:
        def search(self, query, **kw):
            seen.update(kw)
            return Res()

    monkeypatch.setattr(mod, "get_retriever", lambda: R())
    return seen


def test_tool_enforces_date_through_tool_node(monkeypatch):
    """走真实的 LangGraph 图和工具节点（线程池 + 子任务），确认 contextvar 能传到同步工具里。"""
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from LLM.unified_stock_tools import search_filings

    seen = _capture_search(monkeypatch)
    msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_filings",
                "id": "c1",
                "args": {"ticker": "NVDA", "query": "x", "sections": ["1A"]},
            }
        ],
    )

    async def main():
        token = bind_as_of("2024-01-15")
        try:
            g = StateGraph(MessagesState)
            g.add_node("tools", ToolNode([search_filings]))
            g.set_entry_point("tools")
            g.add_edge("tools", END)
            async for _ in g.compile().astream({"messages": [msg]}):
                pass
        finally:
            reset_as_of(token)

    asyncio.run(main())
    assert seen["as_of"] == "2024-01-15"


def test_graph_run_binds_backtest_date_and_clears_it():
    from LLM.graph import FinGraph

    seen = []

    class Stub:
        async def _run_impl(self, *a, **k):
            seen.append(effective_as_of(None))
            return {}

    async def main():
        await FinGraph.run(Stub(), BT_INPUT)  # pyright: ignore[reportArgumentType]
        await FinGraph.run(Stub(), "分析 NVDA")  # pyright: ignore[reportArgumentType]
        return effective_as_of(None)

    assert asyncio.run(main()) is None
    assert seen == ["2024-01-15", None]
