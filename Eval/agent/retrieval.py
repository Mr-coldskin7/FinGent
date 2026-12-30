"""Retrieval cases: the real index builder, retriever and `search_filings` tool on synthetic text."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

from Eval.agent.world import load_json


def run_cases() -> List[Dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="fingent_eval_rag_") as tmp:
        if sys.platform == "win32":
            # Chroma keeps its index mapped for the lifetime of the process.
            # Join the worker before Windows tries to remove the temporary files.
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=1) as pool:
                return pool.submit(_run_cases, Path(tmp)).result()
        return _run_cases(Path(tmp))


def _run_cases(storage: Path) -> List[Dict[str, Any]]:
    from devtools.fake.embedding import HashEmbedding
    from LLM.unified_stock_tools import search_filings
    from RAG import retriever as retriever_mod
    from RAG.build_index import build_index
    from RAG.sec_corpus import SECTION_SPECS, Section

    data = load_json("retrieval.json")
    sections = [
        Section(
            doc_id=f"{s['ticker']}:{s['accession']}:{s['section']}",
            ticker=s["ticker"],
            company=s["ticker"],
            form="10-K",
            fiscal_year=int(s["filed_at"][:4]),
            period_of_report=s["filed_at"],
            filed_at=s["filed_at"],
            accession=s["accession"],
            section=s["section"],
            section_title=f"Item {s['section']}",
            source_url="https://example.com/10-k",
            text="\n\n".join(s["paragraphs"]),
        )
        for s in data["sections"]
    ]
    assert all(s.section in SECTION_SPECS for s in sections)
    out = []
    embedding = HashEmbedding(model_name="hash-eval")
    build_index(
        sections,
        chunk_size=128,
        chunk_overlap=16,
        embed_model=embedding,
        storage_dir=storage,
    )
    # The retriever's score is exp(-cosine distance), so unrelated text scores exp(-1) = 0.37.
    index = retriever_mod.FilingsRetriever(
        chunk_size=128, storage_dir=storage, embed_model=embedding, min_score=0.38
    )
    with mock.patch.object(retriever_mod, "get_retriever", lambda: index):
        for case in data["cases"]:
            text = str(search_filings.invoke(case["args"]))
            expect = case["expect"]
            checks = {"found": expect["found"] in text}
            if "absent" in expect:
                checks["absent"] = expect["absent"] not in text
            out.append({"case": case, "checks": checks, "text": text})
    return out
