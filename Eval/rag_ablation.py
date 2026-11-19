"""answer_relevancy 低分的归因消融：同一批检索证据，4 种回答风格对比。

  A   原始生成提示词（要求引用 + 允许"资料不足"铺垫）      —— 用缓存回答
  A'  A 的回答去掉 [E#] 标记后重新打分（纯确定性变换）       —— 测引用标记污染
  B   直接回答提示词（先给结论、禁铺垫、仍要求引用）          —— 测铺垫/不确定表述的影响
  C   同 B，但不要求引用                                     —— 测引用要求本身的影响

输出：Eval/rag/ablation/ablation_<ts>/ablation.json + 控制台表格。
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from typing import Any, cast

from Eval.rag_eval import EVAL_DIR
from Eval.rag_answer_eval import build_judge

CACHE = EVAL_DIR / "answers/answers_c4e496319f3a.json"
OUT_DIR = EVAL_DIR / "ablation"

# 15 题：4 道 0 分样本（q011/q019/q020/q023）+ 11 道正常样本（中英文、不同章节混合）
IDS = [
    "q011",
    "q019",
    "q020",
    "q023",
    "q001",
    "q002",
    "q004",
    "q006",
    "q009",
    "q013",
    "q017",
    "q025",
    "q029",
    "q034",
    "q044",
]

PROMPT_B = """你是财报分析助手。只能依据下面的 10-K 原文段落回答问题。
规则：
1. 直接回答问题本身，先给结论；不要用"根据原文""资料显示""段落中提到"这类铺垫，也不要用"可能""或许"等不确定表述。
2. 每个事实句末尾标注来源编号 [E#]；编号只能取自下面的段落。
3. 如果原文确实没有答案，只回答一句"资料不足。"，不要做其他解释。
4. 用与问题相同的语言回答，2–4 句。"""

PROMPT_C = """你是财报分析助手。只能依据下面的 10-K 原文段落回答问题。
规则：
1. 直接回答问题本身，先给结论；不要用"根据原文""资料显示""段落中提到"这类铺垫，也不要用"可能""或许"等不确定表述。
2. 如果原文确实没有答案，只回答一句"资料不足。"，不要做其他解释。
3. 用与问题相同的语言回答，2–4 句。"""

_CITE = re.compile(r"\s*\[E\d+\]")


def strip_citations(text: str) -> str:
    return _CITE.sub("", text)


def _invoke_with_retry(llm, msgs, tries: int = 8):
    """裁判/生成 API 延迟波动大且偶发 500（限流）：指数退避重试。"""
    last = None
    for i in range(tries):
        try:
            return str(llm.invoke(msgs).content)
        except Exception as e:  # 5xx / 网络
            last = e
            time.sleep(6 * (i + 1))
    raise last or RuntimeError("tries 必须 >= 1")


def generate(rows, prompt: str, llm):
    from concurrent.futures import ThreadPoolExecutor

    from Eval.rag_answer_eval import _to_lc

    def one(r):
        msgs = _to_lc(
            [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": "【检索结果】\n"
                    + "\n\n".join(
                        f"[段落{i + 1}]\n{c}" for i, c in enumerate(r["contexts"])
                    )
                    + f"\n\n【问题】{r['question']}",
                },
            ]
        )
        return r["id"], _invoke_with_retry(llm, msgs)

    with ThreadPoolExecutor(max_workers=4) as ex:
        return dict(ex.map(one, rows))


def score(
    answers: dict[str, str], rows, judge_model: str
) -> dict[str, list[float | None]]:
    """answer_relevancy + faithfulness 逐题打分。"""
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import Faithfulness, ResponseRelevancy

    llm, emb = build_judge(judge_model)
    samples = [
        SingleTurnSample(
            user_input=r["question"],
            retrieved_contexts=r["contexts"],
            response=answers[r["id"]],
        )
        for r in rows
    ]
    res = evaluate(
        EvaluationDataset(samples=cast(Any, samples)),
        metrics=[ResponseRelevancy(), Faithfulness()],
        llm=llm,
        embeddings=emb,
        run_config=RunConfig(max_workers=16, timeout=600, max_retries=2),
        show_progress=False,
        raise_exceptions=False,
    )
    df = res.to_pandas()
    out: dict[str, list[float | None]] = {}
    for c in ("answer_relevancy", "faithfulness"):
        out[c] = [
            None if (v is None or (isinstance(v, float) and v != v)) else float(v)
            for v in df[c]
        ]
    return out


def mean(xs):
    v = [x for x in xs if x is not None]
    return round(sum(v) / len(v), 3) if v else None


def main() -> None:
    rows_all = json.loads(CACHE.read_text())["rows"]
    rows = [r for r in rows_all if r["id"] in IDS]
    report = json.loads(
        (EVAL_DIR / "answer_reports/20261018_152134/report.json").read_text()
    )
    base_rel = {
        p["id"]: p["scores_by_run"][0]["rag"].get("answer_relevancy")
        for p in report["per_question"]
    }

    from LLM.llm import create_chat_model

    llm = create_chat_model(model_name="deepseek-v4-flash", temperature=0)

    t0 = time.time()
    ans_b = generate(rows, PROMPT_B, llm)
    ans_c = generate(rows, PROMPT_C, llm)
    print(f"生成 B/C 回答：{time.time() - t0:.0f}s")

    judge = "deepseek-v4-pro"

    def safe_score(answers):
        try:
            return score(answers, rows, judge)
        except Exception as e:
            print(f"打分失败（{type(e).__name__}），该变体记 NaN: {e}")
            return {
                "answer_relevancy": [None] * len(rows),
                "faithfulness": [None] * len(rows),
            }

    res_a2 = safe_score({r["id"]: strip_citations(r["rag_answer"]) for r in rows})
    res_b = safe_score(ans_b)
    res_c = safe_score(ans_c)

    table = []
    for i, r in enumerate(rows):
        table.append(
            {
                "id": r["id"],
                "lang": r["lang"],
                "A_relevancy": base_rel.get(r["id"]),
                "A_prime_relevancy": res_a2["answer_relevancy"][i],
                "B_relevancy": res_b["answer_relevancy"][i],
                "C_relevancy": res_c["answer_relevancy"][i],
                "B_faithfulness": res_b["faithfulness"][i],
                "C_faithfulness": res_c["faithfulness"][i],
                "A_len": len(r["rag_answer"]),
                "B_len": len(ans_b[r["id"]]),
                "C_len": len(ans_c[r["id"]]),
            }
        )

    summary = {
        "A_relevancy": mean([t["A_relevancy"] for t in table]),
        "A_prime_relevancy": mean(res_a2["answer_relevancy"]),
        "B_relevancy": mean(res_b["answer_relevancy"]),
        "C_relevancy": mean(res_c["answer_relevancy"]),
        "B_faithfulness": mean(res_b["faithfulness"]),
        "C_faithfulness": mean(res_c["faithfulness"]),
        "avg_len": {
            k: round(sum(t[f"{k}_len"] for t in table) / len(table)) for k in "ABC"
        },
    }
    out = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "ids": IDS,
        "judge": judge,
        "prompt_B": PROMPT_B,
        "prompt_C": PROMPT_C,
        "summary": summary,
        "rows": table,
        "answers_B": ans_b,
        "answers_C": ans_c,
    }
    d = OUT_DIR / f"ablation_{datetime.now():%Y%m%d_%H%M%S}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n逐题（relevancy）：")
    for t in table:
        f = lambda x: "—" if x is None else f"{x:.2f}"
        print(
            f"  {t['id']} {t['lang']}  A={f(t['A_relevancy'])}  A'={f(t['A_prime_relevancy'])}  B={f(t['B_relevancy'])}  C={f(t['C_relevancy'])}"
        )
    print(f"\n产物 → {d}")


if __name__ == "__main__":
    main()
