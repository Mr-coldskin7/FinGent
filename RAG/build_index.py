"""
LlamaIndex 建库：sections.jsonl → Document → SentenceSplitter → 嵌入 → Chroma（+ docstore 供 BM25）。

每套切分参数单独一个 Chroma collection 与目录（RAG/storage/c{chunk_size}/），
便于评测时对比不同 chunk 大小；目录里的 manifest.json 记录建库配置，检索端据此
拒绝"换了嵌入模型却没重建"的混用。

重建是原子的：先写到临时目录和新 collection，全部成功后才替换旧索引，失败时旧索引不受影响。
cite_ids.json 是只增不改的引用编号表（节点 id → E#），语料变化时已有编号不变，已删除节点的编号不复用。

用法
  uv run python -m RAG.build_index                    # 默认 chunk 512 / overlap 64
  uv run python -m RAG.build_index --chunk-size 1024
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.core.storage.docstore import SimpleDocumentStore

from RAG.sec_corpus import RAG_DIR, SECTIONS_PATH, Section, load_sections

STORAGE_DIR = RAG_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64

# 参与嵌入的元数据（让"NVDA 风险因素"这类查询即使不加过滤也能靠近）；其余只用于过滤与展示
EMBED_METADATA_KEYS = {"company", "ticker", "fiscal_year", "section_title"}
CITE_IDS_FILE = "cite_ids.json"


def collection_name(chunk_size: int) -> str:
    return f"filings_c{chunk_size}"


def index_dir(chunk_size: int, storage_dir: Path = STORAGE_DIR) -> Path:
    return storage_dir / f"c{chunk_size}"


def get_embed_model() -> BaseEmbedding:
    """默认嵌入：本地 Ollama。选型依据见 docs/RAG_TODO.md。"""
    from llama_index.embeddings.ollama import OllamaEmbedding

    from config import get_settings

    s = get_settings()
    # Skip the system proxy for a local server: with Ollama down it answered 502, once after
    # 150 s, long enough to time out the whole agent. Direct, the connection is refused at once.
    local = urlparse(s.ollama_base_url).hostname in {"localhost", "127.0.0.1", "::1"}
    return OllamaEmbedding(
        model_name=s.rag_embed_model,
        base_url=s.ollama_base_url,
        embed_batch_size=32,
        client_kwargs={"trust_env": not local},
    )


def embed_model_id(embed_model: BaseEmbedding) -> str:
    return getattr(embed_model, "model_name", None) or type(embed_model).__name__


def section_to_document(sec: Section) -> Document:
    meta: dict[str, Any] = {
        "doc_id": sec.doc_id,
        "ticker": sec.ticker,
        "company": sec.company,
        "form": sec.form,
        "fiscal_year": sec.fiscal_year,
        "period_of_report": sec.period_of_report,
        # Chroma 的 $lte/$gte 只支持数值，日期存成 YYYYMMDD 整数，用于 as_of 时间过滤
        "filed_at": int(sec.filed_at.replace("-", "")),
        "accession": sec.accession,
        "section": sec.section,
        "section_title": sec.section_title,
        "source_url": sec.source_url,
    }
    excluded = [k for k in meta if k not in EMBED_METADATA_KEYS]
    return Document(
        id_=sec.doc_id,
        text=sec.text,
        metadata=meta,
        excluded_embed_metadata_keys=excluded,
        excluded_llm_metadata_keys=excluded,
    )


def split_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[BaseNode]:
    """切分并赋稳定 id：{doc_id}:{序号}。同一切分参数下重建 id 不变，引用和评测可复现。"""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes: list[BaseNode] = []
    for doc in docs:
        for i, node in enumerate(splitter.get_nodes_from_documents([doc])):
            node.id_ = f"{doc.id_}:{i:04d}"
            nodes.append(node)
    return nodes


def corpus_sha256(path: Path) -> str:
    return (
        hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "n/a"
    )


def assign_cite_ids(
    node_ids: Iterable[str], existing: dict[str, str]
) -> dict[str, str]:
    """保留已有编号，新节点按 id 排序接在最大编号之后。"""
    ids = dict(existing)
    next_n = max((int(v[1:]) for v in ids.values()), default=0) + 1
    for node_id in sorted(set(node_ids) - ids.keys()):
        ids[node_id] = f"E{next_n}"
        next_n += 1
    return ids


def load_cite_ids(persist_dir: Path) -> dict[str, str]:
    """读取编号表。旧版索引没有编号表，其编号就是节点 id 排序后的序号，这里按同样规则还原。"""
    path = persist_dir / CITE_IDS_FILE
    if path.exists():
        return json.loads(path.read_text())
    docstore = persist_dir / "docstore.json"
    if not docstore.exists():
        return {}
    return assign_cite_ids(
        SimpleDocumentStore.from_persist_path(str(docstore)).docs, {}
    )


def build_index(
    sections: list[Section],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embed_model: BaseEmbedding | None = None,
    storage_dir: Path = STORAGE_DIR,
    corpus_hash: str | None = None,
) -> dict[str, Any]:
    """建一套索引，返回 manifest。成功后替换同 chunk_size 的旧索引；失败时旧索引保持可用。"""
    import chromadb

    embed_model = embed_model or get_embed_model()
    docs = [section_to_document(s) for s in sections]
    nodes = split_documents(docs, chunk_size, chunk_overlap)

    out_dir = index_dir(chunk_size, storage_dir)
    run_id = uuid.uuid4().hex[:8]
    tmp_dir = out_dir.with_name(f"{out_dir.name}.tmp-{run_id}")
    tmp_dir.mkdir(parents=True)

    client = chromadb.PersistentClient(path=str(storage_dir / "chroma"))
    name = f"{collection_name(chunk_size)}_{run_id}"
    collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    try:
        manifest = _write_index(
            nodes,
            docs,
            sections,
            collection,
            name,
            tmp_dir,
            embed_model,
            chunk_size,
            chunk_overlap,
            corpus_hash,
            load_cite_ids(out_dir),
        )
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _delete_collection(client, name)
        raise

    old_manifest = out_dir / "manifest.json"
    old_collection = (
        json.loads(old_manifest.read_text()).get(
            "collection", collection_name(chunk_size)
        )
        if old_manifest.exists()
        else None
    )
    backup = out_dir.with_name(f"{out_dir.name}.old-{run_id}")
    if out_dir.exists():
        out_dir.rename(backup)
    tmp_dir.rename(out_dir)
    shutil.rmtree(backup, ignore_errors=True)
    if old_collection:
        _delete_collection(client, old_collection)
    return manifest


def _delete_collection(client: Any, name: str) -> None:
    try:
        client.delete_collection(name)
    except Exception:
        pass


def _write_index(
    nodes: list[BaseNode],
    docs: list[Document],
    sections: list[Section],
    collection: Any,
    name: str,
    out_dir: Path,
    embed_model: BaseEmbedding,
    chunk_size: int,
    chunk_overlap: int,
    corpus_hash: str | None,
    prior_cite_ids: dict[str, str],
) -> dict[str, Any]:
    from llama_index.vector_stores.chroma import ChromaVectorStore

    storage = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection)
    )
    storage.docstore.add_documents(
        nodes
    )  # 向量库只存向量；docstore 留一份节点给 BM25 与原文展示

    t0 = time.time()
    VectorStoreIndex(
        nodes, storage_context=storage, embed_model=embed_model, show_progress=True
    )
    elapsed = time.time() - t0
    storage.persist(persist_dir=str(out_dir))

    import llama_index.core

    manifest = {
        "collection": name,
        "embed_model": embed_model_id(embed_model),
        "embed_dim": len(embed_model.get_text_embedding("dimension probe")),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "splitter": "SentenceSplitter",
        "embed_metadata_keys": sorted(EMBED_METADATA_KEYS),
        "corpus_sha256": corpus_hash or "n/a",
        "n_documents": len(docs),
        "n_nodes": len(nodes),
        "tickers": sorted({s.ticker for s in sections}),
        "doc_ids": [d.id_ for d in docs],
        "embed_seconds": round(elapsed, 1),
        "llama_index_version": llama_index.core.__version__,
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    cite_ids = assign_cite_ids((n.node_id for n in nodes), prior_cite_ids)
    (out_dir / CITE_IDS_FILE).write_text(json.dumps(cite_ids, ensure_ascii=False))
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="构建财报向量索引")
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = ap.parse_args()
    sections = load_sections()
    m = build_index(
        sections,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        corpus_hash=corpus_sha256(SECTIONS_PATH),
    )
    print(
        f"\n✓ {m['collection']}: {m['n_documents']} 个章节 → {m['n_nodes']} 个节点，"
        f"{m['embed_model']} {m['embed_dim']} 维，嵌入耗时 {m['embed_seconds']}s"
    )


if __name__ == "__main__":
    main()
