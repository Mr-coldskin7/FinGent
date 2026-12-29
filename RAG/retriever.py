"""
财报检索器：元数据过滤 + 向量 / 混合（向量 + BM25，RRF 融合）检索，输出带编号的证据。

  r = get_retriever()
  res = r.search("出口管制对数据中心业务的影响", ticker="NVDA", sections=["1A"], as_of="2025-12-31")
  res.status        # "ok" | "insufficient"
  res.evidence[0]   # Evidence(id="E237", ticker="NVDA", fiscal_year=2025, section="1A", score=0.71, ...)
  res.to_prompt()   # 给 LLM 的文本，带 [E#] 编号

证据编号 E# 是"全局稳定编号"，由建库时维护的编号表决定（见 RAG/build_index.py），语料变化也不改变已有编号。
agent 一次分析可能多次检索，若每次都从 E1 编号会互相冲突；稳定编号还能由 get_evidence() 反查原文，
供引用校验与前端展示。

"资料不足"的判定（按顺序，先确定性、后统计）
  1. 未收录该 ticker                         → insufficient（确定性）
  2. as_of 之前该 ticker 没有任何已披露财报   → insufficient（确定性，防回测泄漏）
  3. 最高向量相似度 < min_score              → insufficient（阈值由评测校准）
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import BaseNode, NodeWithScore
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

from RAG.build_index import (
    STORAGE_DIR,
    assign_cite_ids,
    collection_name,
    embed_model_id,
    get_embed_model,
    index_dir,
    load_cite_ids,
)
from RAG.sec_corpus import SECTION_SPECS

Mode = Literal["vector", "hybrid"]

DEFAULT_CHUNK_SIZE = 512
# 低于该相似度视为"资料不足"。依据 Eval/rag/reports/20261018_111641（bge-m3）：
#   可回答题最高分 0.62–0.78，不可回答题 0.49–0.70，两者重叠；样本内最优 0.703 会挡掉 27% 可回答题。
#   取 0.60：只拦明显无关的查询，不误挡可回答题；其余由 agent 依据证据自行判断（提示词要求无据则说资料不足）。
#   换嵌入模型必须重新校准。
DEFAULT_MIN_SCORE = 0.60
# 混合检索时每路先取 k * CANDIDATE_FACTOR 个候选再融合
CANDIDATE_FACTOR = 3


@dataclass
class Evidence:
    id: str  # 稳定引用编号 E#（同一套索引内唯一），供回答引用
    node_id: str  # 稳定节点 id：{ticker}:{accession}:{section}:{序号}
    doc_id: str
    ticker: str
    company: str
    fiscal_year: int
    section: str
    section_title: str
    filed_at: str  # YYYY-MM-DD
    source_url: str
    score: float  # 排序分：向量模式 = exp(-余弦距离)，完全无关约为 0.37；混合模式 = RRF 融合分（仅有相对意义）
    text: str
    vector_score: float | None = None  # 向量相似度；混合模式下仅 BM25 命中的段落为 None
    start_char: int | None = None
    end_char: int | None = None

    def header(self) -> str:
        return (
            f"[{self.id}] {self.ticker} 10-K FY{self.fiscal_year} · Item {self.section} "
            f"{self.section_title}（披露于 {self.filed_at}）"
        )


@dataclass
class SearchResult:
    status: Literal["ok", "insufficient"]
    query: str
    mode: str
    filters: dict[str, Any]
    evidence: list[Evidence] = field(default_factory=list)
    reason: str = ""
    top_vector_score: float | None = None
    latency_ms: float = 0.0

    def to_prompt(self, max_chars: int = 1500) -> str:
        """给 agent 的工具返回文本。"""
        if self.status != "ok":
            return f"[资料不足] {self.reason}。请如实说明财报资料不足，不要编造。"
        parts = [
            f"检索到 {len(self.evidence)} 段财报原文。引用时在论点后标注段落编号，如 [{self.evidence[0].id}]；"
            "只能引用下列编号，不要编造编号或内容。"
        ]
        for e in self.evidence:
            text = e.text if len(e.text) <= max_chars else e.text[:max_chars] + " …"
            parts.append(f"{e.header()}\n{text}\n来源：{e.source_url}")
        return "\n\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_of_int(as_of: str | date | None) -> int | None:
    if as_of is None or as_of == "":
        return None
    s = as_of.isoformat() if isinstance(as_of, date) else str(as_of)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        raise ValueError(f"as_of 需为 YYYY-MM-DD，收到 {as_of!r}")
    return int(s.replace("-", ""))


_SECTION_ID = re.compile(r"(?<![0-9A-Z])(1A|1|7)(?![0-9A-Z])")
_SECTION_NAMES = {
    "RISK FACTOR": "1A",
    "风险": "1A",
    "BUSINESS": "1",
    "业务": "1",
    "MD&A": "7",
    "MANAGEMENT": "7",
    "管理层": "7",
}


def normalize_sections(sections: list[str]) -> list[str]:
    """把模型可能传的写法（"Item 1A."、"1A Risk Factors"、"MD&A"）归一到索引里的章节号。

    未收录的章节（如 7A、8）直接报错：否则过滤条件匹配不到任何段落，会被误报成"资料不足"。
    """
    out: list[str] = []
    for raw in sections:
        s = str(raw).upper().replace("ITEM", " ")
        m = _SECTION_ID.search(s)
        found = (
            m.group(1)
            if m
            else next((v for k, v in _SECTION_NAMES.items() if k in s), None)
        )
        if found is None:
            raise ValueError(
                f"未收录的章节 {raw!r}，sections 只能取 {sorted(SECTION_SPECS)}"
            )
        if found not in out:
            out.append(found)
    return out


def _fmt_date(yyyymmdd: int) -> str:
    s = str(yyyymmdd)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


class FilingsRetriever:
    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        storage_dir: Path = STORAGE_DIR,
        embed_model: BaseEmbedding | None = None,
        min_score: float = DEFAULT_MIN_SCORE,
    ):
        import chromadb
        from llama_index.vector_stores.chroma import ChromaVectorStore

        persist = index_dir(chunk_size, storage_dir)
        manifest_path = persist / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} 不存在，先运行 uv run python -m RAG.build_index --chunk-size {chunk_size}"
            )
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text())
        self.embed_model = embed_model or get_embed_model()
        if embed_model_id(self.embed_model) != self.manifest["embed_model"]:
            raise RuntimeError(
                f"嵌入模型不一致：索引用 {self.manifest['embed_model']} 建立，"
                f"当前配置为 {embed_model_id(self.embed_model)}。换模型必须重建索引。"
            )
        self.min_score = min_score

        client = chromadb.PersistentClient(path=str(storage_dir / "chroma"))
        vector_store = ChromaVectorStore(
            chroma_collection=client.get_collection(
                self.manifest.get("collection", collection_name(chunk_size))
            )
        )
        self.index = VectorStoreIndex.from_vector_store(
            vector_store, embed_model=self.embed_model
        )
        self.docstore = StorageContext.from_defaults(persist_dir=str(persist)).docstore
        self.nodes: list[BaseNode] = list(self.docstore.docs.values())
        self.cite_ids: dict[str, str] = assign_cite_ids(
            (n.node_id for n in self.nodes), load_cite_ids(persist)
        )
        self.node_by_cite: dict[str, BaseNode] = {
            self.cite_ids[n.node_id]: n for n in self.nodes
        }

        # ticker -> 已收录财报的披露日期列表，用于确定性的"资料不足"判断
        self.filed_dates: dict[str, list[int]] = {}
        for n in self.nodes:
            self.filed_dates.setdefault(n.metadata["ticker"], [])
            if n.metadata["filed_at"] not in self.filed_dates[n.metadata["ticker"]]:
                self.filed_dates[n.metadata["ticker"]].append(n.metadata["filed_at"])
        self._bm25_cache: dict[tuple, Any] = {}

    @property
    def tickers(self) -> list[str]:
        return sorted(self.filed_dates)

    # ── 过滤 ──────────────────────────────────────────────────────────

    @staticmethod
    def build_filters(
        ticker: str | None, sections: list[str] | None, as_of_int: int | None
    ) -> MetadataFilters | None:
        fs: list[MetadataFilter | MetadataFilters] = []
        if ticker:
            fs.append(
                MetadataFilter(key="ticker", value=ticker, operator=FilterOperator.EQ)
            )
        if sections:
            if len(sections) == 1:
                fs.append(
                    MetadataFilter(
                        key="section", value=sections[0], operator=FilterOperator.EQ
                    )
                )
            else:
                fs.append(
                    MetadataFilter(
                        key="section", value=sections, operator=FilterOperator.IN
                    )
                )
        if as_of_int is not None:
            fs.append(
                MetadataFilter(
                    key="filed_at", value=as_of_int, operator=FilterOperator.LTE
                )
            )
        return MetadataFilters(filters=fs) if fs else None

    @staticmethod
    def _match(
        node: BaseNode,
        ticker: str | None,
        sections: list[str] | None,
        as_of_int: int | None,
    ) -> bool:
        m = node.metadata
        return (
            (not ticker or m["ticker"] == ticker)
            and (not sections or m["section"] in sections)
            and (as_of_int is None or m["filed_at"] <= as_of_int)
        )

    def _bm25(
        self,
        ticker: str | None,
        sections: list[str] | None,
        as_of_int: int | None,
        top_k: int,
    ):
        """BM25 不支持向量库过滤，按同样条件在内存里筛节点后建检索器（按条件缓存）。"""
        from llama_index.retrievers.bm25 import BM25Retriever

        key = (ticker, tuple(sections or ()), as_of_int, top_k)
        if key not in self._bm25_cache:
            subset = [
                n for n in self.nodes if self._match(n, ticker, sections, as_of_int)
            ]
            self._bm25_cache[key] = BM25Retriever.from_defaults(
                nodes=subset, similarity_top_k=min(top_k, len(subset))
            )
        return self._bm25_cache[key]

    # ── 检索 ──────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        ticker: str | None = None,
        sections: list[str] | None = None,
        as_of: str | date | None = None,
        k: int = 5,
        mode: Mode = "vector",
        min_score: float | None = None,
    ) -> SearchResult:
        t0 = time.perf_counter()
        ticker = ticker.upper().strip() if ticker else None
        sections = normalize_sections(sections) if sections else None
        as_of_int = _as_of_int(as_of)
        threshold = self.min_score if min_score is None else min_score
        filters_desc = {
            "ticker": ticker,
            "sections": sections,
            "as_of": as_of and str(as_of),
        }

        def done(status, evidence=None, reason="", top=None) -> SearchResult:
            return SearchResult(
                status=status,
                query=query,
                mode=mode,
                filters=filters_desc,
                evidence=evidence or [],
                reason=reason,
                top_vector_score=top,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

        # 1–2. 确定性的资料不足
        if ticker and ticker not in self.filed_dates:
            return done(
                "insufficient",
                reason=f"财报库未收录 {ticker}（已收录：{', '.join(self.tickers)}）",
            )
        if (
            ticker
            and as_of_int is not None
            and min(self.filed_dates[ticker]) > as_of_int
        ):
            return done(
                "insufficient",
                reason=f"{as_of} 之前 {ticker} 没有已收录的 10-K（最早披露于 {_fmt_date(min(self.filed_dates[ticker]))}）",
            )

        filters = self.build_filters(ticker, sections, as_of_int)
        n_cand = k * CANDIDATE_FACTOR if mode == "hybrid" else k
        vec_hits = self.index.as_retriever(
            similarity_top_k=n_cand, filters=filters
        ).retrieve(query)
        top = max((h.score or 0.0) for h in vec_hits) if vec_hits else None

        # 3. 统计意义上的资料不足：最相近的段落也不够像
        if top is None or top < threshold:
            return done(
                "insufficient",
                reason=f"最高相似度 {top or 0:.2f} 低于阈值 {threshold:.2f}",
                top=top,
            )

        # 必须在融合前记下：QueryFusionRetriever 会原地改写 NodeWithScore.score 为 RRF 分
        vec_scores = {h.node.node_id: h.score for h in vec_hits}
        hits = (
            vec_hits[:k]
            if mode == "vector"
            else self._fuse(query, vec_hits, ticker, sections, as_of_int, k)
        )
        evidence = [self._to_evidence(h, vec_scores.get(h.node.node_id)) for h in hits]
        return done("ok", evidence=evidence, top=top)

    def _fuse(
        self, query, vec_hits, ticker, sections, as_of_int, k
    ) -> list[NodeWithScore]:
        """向量 + BM25，用 LlamaIndex QueryFusionRetriever 做倒数排名融合（RRF）。"""
        from llama_index.core.llms import MockLLM
        from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
        from llama_index.core.retrievers.fusion_retriever import FUSION_MODES

        class _Fixed(BaseRetriever):  # 复用已算好的向量结果，避免重复嵌入
            def __init__(self, hits):
                super().__init__()
                self._hits = hits

            def _retrieve(self, query_bundle):
                return self._hits

        bm25 = self._bm25(ticker, sections, as_of_int, len(vec_hits))
        fusion = QueryFusionRetriever(
            [_Fixed(vec_hits), bm25],
            mode=FUSION_MODES.RECIPROCAL_RANK,
            similarity_top_k=k,
            num_queries=1,  # 不让 LLM 改写查询，因此不需要真实 LLM
            use_async=False,
            llm=MockLLM(),
        )
        return fusion.retrieve(query)

    def get_evidence(self, cite_id: str) -> Evidence | None:
        """按稳定编号反查证据（score 置 0）；编号不存在返回 None。"""
        node = self.node_by_cite.get(cite_id.upper().strip("[] "))
        return (
            self._to_evidence(NodeWithScore(node=node, score=0.0), None)
            if node
            else None
        )

    def _to_evidence(self, h: NodeWithScore, vector_score: float | None) -> Evidence:
        m = h.node.metadata
        return Evidence(
            id=self.cite_ids[h.node.node_id],
            node_id=h.node.node_id,
            doc_id=m["doc_id"],
            ticker=m["ticker"],
            company=m["company"],
            fiscal_year=m["fiscal_year"],
            section=m["section"],
            section_title=m["section_title"],
            filed_at=_fmt_date(m["filed_at"]),
            source_url=m["source_url"],
            score=round(float(h.score or 0.0), 4),
            text=h.node.get_content(),
            start_char=getattr(h.node, "start_char_idx", None),
            end_char=getattr(h.node, "end_char_idx", None),
            vector_score=None
            if vector_score is None
            else round(float(vector_score), 4),
        )


_retrievers: dict[int, tuple[int | None, FilingsRetriever]] = {}


def get_retriever(chunk_size: int = DEFAULT_CHUNK_SIZE) -> FilingsRetriever:
    """进程级单例（加载 Chroma 与 docstore 约 1s，不要每次调用都重建）；索引重建后自动重新加载。"""
    manifest = index_dir(chunk_size) / "manifest.json"
    stamp = manifest.stat().st_mtime_ns if manifest.exists() else None
    cached = _retrievers.get(chunk_size)
    if cached and cached[0] == stamp:
        return cached[1]
    retriever = FilingsRetriever(chunk_size=chunk_size)
    _retrievers[chunk_size] = (stamp, retriever)
    return retriever
