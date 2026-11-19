"""
引用校验：agent 回答中的 [E#] 必须出现在它本次调用 search_filings 的结果里。

纯函数、零成本、可确定性复现，用来补充（而不是替代）LLM 裁判式的 faithfulness：
  - 这里只能证明"引用的编号确实是检索给它的"，抓得住编造编号；
  - 证明不了"这句话确实被该段落支持"，那一层交给 RAGAS faithfulness（见 docs/RAG_TODO.md）。
"""

from __future__ import annotations

import re
from typing import Any, Iterable

FILINGS_TOOL_NAME = "search_filings"

# [E12] / [E12, E13] / [E12][E3] / 【E12】 / [e12；E13]
_BRACKET = re.compile(r"[\[\u3010]([^\]\u3011]{1,80})[\]\u3011]")
_ID = re.compile(r"\bE(\d{1,5})\b", re.IGNORECASE)
# 工具返回中每段证据的标题行以 "[E#] " 开头（见 SearchResult.to_prompt）
_RETRIEVED = re.compile(r"(?m)^\[(E\d{1,5})\]\s")


def extract_cited(text: str) -> list[str]:
    """按首次出现顺序返回回答中引用的证据编号（去重、统一大写）。"""
    out: list[str] = []
    for m in _BRACKET.finditer(text or ""):
        for idm in _ID.finditer(m.group(1)):
            cid = f"E{int(idm.group(1))}"
            if cid not in out:
                out.append(cid)
    return out


def retrieved_ids(tool_outputs: Iterable[str]) -> list[str]:
    out: list[str] = []
    for content in tool_outputs:
        for cid in _RETRIEVED.findall(str(content)):
            if cid not in out:
                out.append(cid)
    return out


def filings_tool_outputs(messages: Iterable[Any]) -> list[str]:
    """从 LangChain 消息列表中取出 search_filings 的返回内容。"""
    return [
        str(getattr(m, "content", ""))
        for m in messages
        if type(m).__name__ == "ToolMessage"
        and getattr(m, "name", "") == FILINGS_TOOL_NAME
    ]


def check_citations(answer: str, retrieved: list[str]) -> dict[str, Any]:
    cited = extract_cited(answer)
    pool = set(retrieved)
    valid = [c for c in cited if c in pool]
    invalid = [c for c in cited if c not in pool]
    return {
        "retrieved": retrieved,
        "cited": cited,
        "valid": valid,
        "invalid": invalid,  # 引用了检索结果里没有的编号 → 编造
        "valid_rate": round(len(valid) / len(cited), 3) if cited else None,
        "used_evidence": bool(valid),
    }


def citation_report(
    answer: str, messages: Iterable[Any], with_evidence: bool = True
) -> dict[str, Any] | None:
    """agent 本次未调用 search_filings 时返回 None；否则返回校验结果（可附带被引段落详情供前端展示）。"""
    outputs = filings_tool_outputs(messages)
    if not outputs:
        return None
    report = check_citations(answer, retrieved_ids(outputs))
    report["evidence"] = {}
    if with_evidence and report["valid"]:
        try:
            from RAG.retriever import get_retriever

            r = get_retriever()
            for cid in report["valid"]:
                e = r.get_evidence(cid)
                if e:
                    report["evidence"][cid] = {
                        "header": e.header().split("] ", 1)[-1],
                        "ticker": e.ticker,
                        "fiscal_year": e.fiscal_year,
                        "section": e.section,
                        "section_title": e.section_title,
                        "filed_at": e.filed_at,
                        "source_url": e.source_url,
                        "text": e.text,
                    }
        except Exception:  # 证据详情只用于展示，失败不影响校验结果
            pass
    return report
