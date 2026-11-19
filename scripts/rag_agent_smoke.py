"""
单 agent + 财报 RAG 冒烟：跑一次 agent，打印工具调用、最终回答与引用校验。

  uv run python scripts/rag_agent_smoke.py --agent risk-manager --stock NVDA
  # 云端 key 不可用时用本地模型（先 ollama create qwen2.5-7b-32k，见 docs/RAG_TODO.md）
  uv run python scripts/rag_agent_smoke.py --agent morefit --stock AAPL \\
      --model qwen2.5-7b-32k --base-url http://localhost:11434/v1 --api-key ollama
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="risk-manager")
    ap.add_argument("--stock", default="NVDA")
    ap.add_argument("--question", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    from LLM.llm import create_chat_model
    from LLM.registry import discover_skills, instantiate
    from RAG.citations import citation_report

    discover_skills()
    model = create_chat_model(
        model_name=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=0.3,
    )
    agent = instantiate(args.agent, model)
    question = args.question or f"{args.stock} 现在适合买入吗？主要风险是什么？"
    prompt = (
        agent.format_prompt(args.stock, question)
        if hasattr(agent, "format_prompt")
        else question
    )

    t0 = time.time()
    resp = await agent.achat(prompt, thread_id=f"smoke_{args.agent}_{int(t0)}")
    print(f"\n=== {args.agent} · {args.stock} · {time.time() - t0:.0f}s ===\n")

    for m in resp.messages:
        kind = type(m).__name__
        tool_calls = getattr(m, "tool_calls", None) or []
        if kind == "AIMessage" and tool_calls:
            for tc in tool_calls:
                print(
                    f"→ 调用 {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)[:160]})"
                )
        elif kind == "ToolMessage":
            first = str(m.content).splitlines()[0] if m.content else ""
            print(f"  ← {getattr(m, 'name', '')}: {first[:120]}")

    print("\n--- 最终回答 ---\n" + (resp.final_answer or "")[:2500])
    rep = citation_report(resp.final_answer or "", resp.messages)
    print("\n--- 引用校验 ---")
    if rep is None:
        print("本次未调用 search_filings")
    else:
        print(
            json.dumps(
                {
                    k: rep[k]
                    for k in ("retrieved", "cited", "valid", "invalid", "valid_rate")
                },
                ensure_ascii=False,
            )
        )
        for cid, e in rep["evidence"].items():
            print(f"  [{cid}] {e['header']}  {e['source_url']}")

    out_dir = Path(__file__).resolve().parent.parent / "logs" / "rag_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.agent}_{args.stock}.json"
    out.write_text(
        json.dumps(
            {
                "agent": args.agent,
                "stock": args.stock,
                "question": question,
                "answer": resp.final_answer,
                "citations": rep,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\n结果已保存 → {out.relative_to(out.parent.parent.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
