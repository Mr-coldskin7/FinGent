"""建库与检索（离线：确定性哈希嵌入 + 临时 Chroma，不依赖 Ollama 与网络）。"""

import hashlib
import math
import re

import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("chromadb")

from llama_index.core.base.embeddings.base import BaseEmbedding  # noqa: E402
from llama_index.core.schema import TextNode  # noqa: E402

from RAG.build_index import build_index, split_documents, section_to_document  # noqa: E402
from RAG.retriever import FilingsRetriever  # noqa: E402
from RAG.sec_corpus import Section  # noqa: E402


class HashEmbedding(BaseEmbedding):
    """词袋哈希嵌入：同词越多越相似。足以检验过滤与排序逻辑，不需要真实模型。"""

    dim: int = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vec(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vec(query)


def _section(ticker, acc, sec, filed, body) -> Section:
    titles = {
        "1": "Business",
        "1A": "Risk Factors",
        "7": "Management's Discussion and Analysis",
    }
    return Section(
        doc_id=f"{ticker}:{acc}:{sec}",
        ticker=ticker,
        company=f"{ticker} Corp",
        form="10-K",
        fiscal_year=int(filed[:4]),
        period_of_report=filed,
        filed_at=filed,
        accession=acc,
        section=sec,
        section_title=titles[sec],
        source_url=f"https://sec.example/{ticker}/{acc}",
        text=body,
    )


def _para(topic: str, n: int = 60) -> str:
    return " ".join([topic] * n) + "."


SECTIONS = [
    _section(
        "NVDA",
        "a-25",
        "1A",
        "2025-02-26",
        _para("export controls china restrictions")
        + "\n\n"
        + _para("foundry tsmc supply"),
    ),
    _section(
        "NVDA",
        "a-26",
        "1A",
        "2026-02-25",
        _para("export controls license requirements"),
    ),
    _section("NVDA", "a-26", "7", "2026-02-25", _para("data center revenue growth")),
    _section(
        "AAPL",
        "b-25",
        "1A",
        "2025-10-31",
        _para("china manufacturing outsourcing partners"),
    ),
    _section("AAPL", "b-25", "1", "2025-10-31", _para("iphone mac ipad products")),
]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("rag_storage")
    emb = HashEmbedding(model_name="hash-test")
    manifest = build_index(
        SECTIONS, chunk_size=128, chunk_overlap=16, embed_model=emb, storage_dir=d
    )
    return d, emb, manifest


@pytest.fixture(scope="module")
def retriever(store):
    d, emb, _ = store
    return FilingsRetriever(
        chunk_size=128, storage_dir=d, embed_model=emb, min_score=0.1
    )


# ── 建库 ──────────────────────────────────────────────────────────────


def test_node_ids_are_stable_and_spans_match_source():
    docs = [section_to_document(s) for s in SECTIONS]
    a = split_documents(docs, 128, 16)
    b = split_documents(docs, 128, 16)
    assert [n.id_ for n in a] == [n.id_ for n in b]
    assert a[0].id_ == "NVDA:a-25:1A:0000"
    src = {s.doc_id: s.text for s in SECTIONS}
    for n in a:
        assert isinstance(n, TextNode)
        assert src[n.metadata["doc_id"]][n.start_char_idx : n.end_char_idx] == n.text


def test_url_and_ids_not_embedded():
    doc = section_to_document(SECTIONS[0])
    from llama_index.core.schema import MetadataMode

    embedded = doc.get_content(metadata_mode=MetadataMode.EMBED)
    assert "NVDA" in embedded and "Risk Factors" in embedded
    assert "sec.example" not in embedded and "a-25" not in embedded


def test_manifest_records_config(store):
    _, _, m = store
    assert m["embed_model"] == "hash-test" and m["chunk_size"] == 128
    assert (
        m["tickers"] == ["AAPL", "NVDA"] and m["n_documents"] == 5 and m["n_nodes"] >= 5
    )


def test_embed_model_mismatch_refused(store):
    d, _, _ = store
    with pytest.raises(RuntimeError, match="嵌入模型不一致"):
        FilingsRetriever(
            chunk_size=128, storage_dir=d, embed_model=HashEmbedding(model_name="other")
        )


def test_missing_index_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index"):
        FilingsRetriever(
            chunk_size=128,
            storage_dir=tmp_path,
            embed_model=HashEmbedding(model_name="x"),
        )


# ── 过滤 ──────────────────────────────────────────────────────────────


def test_ticker_filter(retriever):
    res = retriever.search("china", ticker="aapl", k=10)
    assert res.status == "ok" and {e.ticker for e in res.evidence} == {"AAPL"}


def test_multi_section_filter(retriever):
    res = retriever.search(
        "export data center revenue", ticker="NVDA", sections=["1A", "7"], k=10
    )
    assert {e.section for e in res.evidence} == {"1A", "7"}
    res = retriever.search(
        "export data center revenue", ticker="NVDA", sections=["Item 7"], k=10
    )
    assert {e.section for e in res.evidence} == {"7"}


def test_as_of_excludes_later_filings(retriever):
    res = retriever.search("export controls", ticker="NVDA", as_of="2025-12-31", k=10)
    assert res.status == "ok"
    assert {e.filed_at for e in res.evidence} == {"2025-02-26"}


def test_as_of_before_first_filing_is_insufficient(retriever):
    res = retriever.search("export controls", ticker="NVDA", as_of="2024-06-01")
    assert (
        res.status == "insufficient" and "2025-02-26" in res.reason and not res.evidence
    )


def test_unknown_ticker_is_insufficient(retriever):
    res = retriever.search("autopilot", ticker="TSLA")
    assert res.status == "insufficient" and "TSLA" in res.reason


def test_low_similarity_is_insufficient(retriever):
    res = retriever.search("export controls", ticker="NVDA", min_score=0.999)
    assert res.status == "insufficient" and "阈值" in res.reason


def test_bad_as_of_format_raises(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", as_of="2025/01/01")


# ── 排序与输出 ────────────────────────────────────────────────────────


def test_vector_ranking_prefers_matching_topic(retriever):
    res = retriever.search("tsmc foundry supply", ticker="NVDA", k=3)
    assert "tsmc" in res.evidence[0].text


def test_hybrid_keeps_vector_scores_and_numbering(retriever):
    res = retriever.search("tsmc foundry supply", ticker="NVDA", mode="hybrid", k=3)
    assert res.status == "ok" and len({e.id for e in res.evidence}) == len(res.evidence)
    # RRF 融合分很小；向量分数需在融合前保留（QueryFusionRetriever 会原地改写 score）
    top = res.evidence[0]
    assert top.vector_score is not None and top.vector_score > top.score


def test_prompt_contains_citation_ids_and_sources(retriever):
    res = retriever.search("export controls", ticker="NVDA", k=2)
    p = res.to_prompt()
    assert (
        f"[{res.evidence[0].id}]" in p
        and "https://sec.example/NVDA" in p
        and "不要编造" in p
    )


def test_cite_ids_are_global_and_resolvable(retriever):
    a = retriever.search("export controls", ticker="NVDA", k=3)
    b = retriever.search("china manufacturing", ticker="AAPL", k=3)
    # 两次检索的编号不冲突：同一编号必然指向同一段落
    by_id = {e.id: e.node_id for e in a.evidence + b.evidence}
    for e in a.evidence + b.evidence:
        assert by_id[e.id] == e.node_id
    got = retriever.get_evidence(a.evidence[0].id)
    assert (
        got is not None
        and got.node_id == a.evidence[0].node_id
        and got.text == a.evidence[0].text
    )
    assert retriever.get_evidence("[E99999]") is None


def test_insufficient_prompt_tells_agent_not_to_fabricate(retriever):
    p = retriever.search("x", ticker="TSLA").to_prompt()
    assert p.startswith("[资料不足]") and "不要编造" in p
