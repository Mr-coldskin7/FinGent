"""
财报 RAG 回答层评测（RAGAS + 确定性引用校验）。

与检索层（Eval/rag_eval.py）的分工
  - 检索层：找没找对段落（hit@k、MRR），确定性、可复现；
  - 回答层（本文件）：回答是否忠于证据（faithfulness）、是否切题（response relevancy）、
    参考答案覆盖度（factual correctness）、引用是否有效（代码校验），并与"不给证据直接答"的对照组比较。

流程
  1. generate：对黄金集中 45 道可回答题，用与线上 search_filings 相同的检索配置取证据，
     用与 agent 相同的引用规则生成回答；另生成对照组回答（不给证据）。结果缓存到 Eval/rag/answers/。
  2. score：RAGAS 打分。裁判 = 固定版本的云端模型（temperature=0），嵌入 = 本地 bge-m3。
     同一批回答打分 --judge-runs 次（默认 2），报告两次之间的波动。
  3. 报告写入 Eval/rag/answer_reports/<ts>/report.{json,md}。

用法
  uv run python -m Eval.rag_answer_eval run                    # 生成（如无缓存）+ 打分 + 报告
  uv run python -m Eval.rag_answer_eval run --regen            # 重新生成回答
  uv run python -m Eval.rag_answer_eval run --judge-model deepseek-v4-pro --judge-runs 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from Eval.rag_eval import EVAL_DIR, GOLDEN_PATH, _judge

ANSWERS_DIR = EVAL_DIR / "answers"
REPORTS_DIR = EVAL_DIR / "answer_reports"
GEN_MODEL = "deepseek-v4-flash"  # 与线上 agent 相同
DEFAULT_JUDGE = "deepseek-v4-pro"  # 与生成模型不同，避免自评
K = 4  # 与 search_filings 工具默认值一致

# 与 LLM/skills/*/SKILL.md 中的引用规则保持一致（改 SKILL 时同步改这里）
# v2（2026-10-19）：直接回答风格，与生产 agent 的 SKILL 行为对齐——消融（§8.1）证明
# "根据原文"式铺垫会被 answer_relevancy 判 noncommittal 拉低，而那不是生产行为。
RAG_SYSTEM = """你是财报分析助手。只能依据下面的 10-K 原文段落回答问题。
规则：
1. 直接回答问题本身，先给结论；不要用"根据原文""资料显示""段落中提到"这类铺垫，也不要重复问题。
2. 每个事实句末尾标注来源编号 [E#]；编号只能取自下面的段落；数字必须与原文一致，不得改动。
3. 原文确实没有答案时，只回答一句"资料不足。"，不要编造，不要做其他解释。
4. 用与问题相同的语言回答，2–4 句。"""

NORAG_SYSTEM = "你是财报分析助手。请根据你已有的知识回答问题，用与问题相同的语言，3–6 句。不确定时请说明。"

# 拒答/对冲式回答的判定：与生成提示词规则 3 对应（模型被要求在没有答案时说"资料不足"）。
# answer_relevancy 会把这类回答判为 noncommittal 给 0 分，因此 relevancy 只在非拒答子集上报，
# 拒答行为由检索层的拒答指标衡量（见 docs/RAG_TODO.md §8.1）。
REFUSAL_LIKE = re.compile(
    r"资料不足|无法从年报|没有提及|cannot be determined|do not (specifically )?(address|specify)|"
    r"not specifically address|does not (specifically )?address|无法确定|尚未确定|仍在评估",
    re.IGNORECASE,
)


def refusal_subset_relevancy(
    rows: list[dict[str, Any]], runs0: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """剔除拒答式回答后的均值（rag/norag 各自判定）。

    覆盖 answer_relevancy（两臂）与 faithfulness（仅 rag）：拒答式回答（"资料不足。"）
    没有任何事实主张，但会被两个指标分别判为 noncommittal 0 分 / 忠实度 ~0，
    因此只在非拒答子集上报；拒答行为本身由检索层拒答指标衡量。
    """
    answer_key = {"rag": "rag_answer", "norag": "norag_answer"}
    out: dict[str, Any] = {}
    for arm in ("rag", "norag"):
        vals, excluded = [], 0
        scores = runs0.get(arm, {}).get("answer_relevancy", [])
        for i, r in enumerate(rows):
            score = scores[i] if i < len(scores) else None
            if score is None:
                continue
            if REFUSAL_LIKE.search(r.get(answer_key[arm], "") or ""):
                excluded += 1
            else:
                vals.append(score)
        out[arm] = mean_ci(vals)
        out[f"excluded_{arm}"] = excluded
    # faithfulness 仅 rag 臂；拒答式回答同样会被判 ~0 分
    vals, excluded = [], 0
    scores = runs0.get("rag", {}).get("faithfulness", [])
    for i, r in enumerate(rows):
        score = scores[i] if i < len(scores) else None
        if score is None:
            continue
        if REFUSAL_LIKE.search(r.get("rag_answer", "") or ""):
            excluded += 1
        else:
            vals.append(score)
    out["faithfulness_rag"] = mean_ci(vals)
    out["excluded_faithfulness_rag"] = excluded
    return out


def _cache_key(golden_path: Path, gen_model: str, k: int) -> str:
    """回答缓存键：黄金集内容 + 索引 manifest + 生成模型 + 检索参数。任一变化即失效。"""
    from RAG.build_index import index_dir

    h = hashlib.sha256()
    h.update(golden_path.read_bytes())
    h.update((index_dir(512) / "manifest.json").read_bytes())
    h.update(f"{gen_model}|{k}|{RAG_SYSTEM}|{NORAG_SYSTEM}".encode())
    return h.hexdigest()[:12]


# ── 1. 生成 ───────────────────────────────────────────────────────────


def generate(golden_path: Path, gen_model: str, k: int, workers: int) -> dict[str, Any]:
    from LLM.llm import create_chat_model
    from RAG.retriever import get_retriever

    llm = create_chat_model(model_name=gen_model, temperature=0)
    r = get_retriever(512)
    qs = [
        q
        for q in json.loads(golden_path.read_text())["questions"]
        if q["kind"] == "in_scope"
    ]

    def one(q: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        res = r.search(q["question"], ticker=q["ticker"], k=k)  # 默认阈值：与线上一致
        ctx_text = res.to_prompt()
        contexts = [e.text for e in res.evidence]
        rag_msg = [
            {"role": "system", "content": RAG_SYSTEM},
            {
                "role": "user",
                "content": f"【检索结果】\n{ctx_text}\n\n【问题】{q['question']}",
            },
        ]
        rag_answer = str(llm.invoke(_to_lc(rag_msg)).content)
        norag_answer = str(
            llm.invoke(
                _to_lc(
                    [
                        {"role": "system", "content": NORAG_SYSTEM},
                        {"role": "user", "content": q["question"]},
                    ]
                )
            ).content
        )
        from RAG.citations import check_citations

        cit = check_citations(rag_answer, [e.id for e in res.evidence])
        return {
            "id": q["id"],
            "lang": q["lang"],
            "ticker": q["ticker"],
            "section": q["section"],
            "question": q["question"],
            "reference": q["quote"],
            "retrieval_status": res.status,
            "retrieved_ids": [e.id for e in res.evidence],
            "contexts": contexts,
            "rag_answer": rag_answer,
            "norag_answer": norag_answer,
            "citations": cit,
            "retrieval_hit_rank": _judge(
                {
                    "gold_doc_id": q["gold_doc_id"],
                    "ticker": q["ticker"],
                    "quote": q["quote"],
                    "gold_start": q["gold_start"],
                    "gold_end": q["gold_end"],
                },
                res.evidence,
            )[1],
            "gen_seconds": round(time.time() - t0, 1),
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, qs))
    return {"gen_model": gen_model, "k": k, "rows": rows}


def _to_lc(msgs: list[dict[str, str]]):
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    m = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
    return [m[x["role"]](content=x["content"]) for x in msgs]


def load_or_generate(
    golden_path: Path, regen: bool, gen_model: str, k: int, workers: int
) -> dict[str, Any]:
    key = _cache_key(golden_path, gen_model, k)
    path = ANSWERS_DIR / f"answers_{key}.json"
    if path.exists() and not regen:
        print(f"使用缓存回答 {path.name}")
        return json.loads(path.read_text())
    print(f"生成回答（{gen_model}，k={k}）…")
    data = generate(golden_path, gen_model, k, workers)
    data["cache_key"] = key
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"回答已缓存 → {path}")
    return data


# ── 2. RAGAS 打分 ─────────────────────────────────────────────────────


def build_judge(judge_model: str):
    from langchain_community.embeddings import OllamaEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    from LLM.llm import create_chat_model

    from config import get_settings

    s = get_settings()
    llm = LangchainLLMWrapper(
        cast(Any, create_chat_model(model_name=judge_model, temperature=0))
    )
    emb = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=s.rag_embed_model, base_url=s.ollama_base_url)
    )
    return llm, emb


def score_once(
    rows: list[dict[str, Any]], judge_model: str, workers: int
) -> dict[str, dict[str, Any]]:
    """返回 {"rag": {metric: [per-question values]}, "norag": {...}}。NaN 表示该指标无法计算。"""
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextRecall,
        ResponseRelevancy,
    )

    llm, emb = build_judge(judge_model)
    # 裁判调用延迟波动很大（同一请求 2–46 秒），靠并发摊薄总耗时；单次超时放宽
    run_cfg = RunConfig(max_workers=workers, timeout=600, max_retries=2)
    out: dict[str, dict[str, Any]] = {}

    # 有证据的一组：四个指标全算
    rag_samples = [
        SingleTurnSample(
            user_input=r["question"],
            retrieved_contexts=r["contexts"],
            response=r["rag_answer"],
            reference=r["reference"],
        )
        for r in rows
    ]
    res = evaluate(
        EvaluationDataset(samples=cast(Any, rag_samples)),
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextRecall(),
            FactualCorrectness(mode="recall"),
        ],
        llm=llm,
        embeddings=emb,
        run_config=run_cfg,
        show_progress=False,
        raise_exceptions=False,
    )
    out["rag"] = _columns(res)

    # 对照组：没有证据。Faithfulness / 上下文召回不适用，只算回答相关性与参考答案正确性
    norag_samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["norag_answer"],
            reference=r["reference"],
        )
        for r in rows
    ]
    res = evaluate(
        EvaluationDataset(samples=cast(Any, norag_samples)),
        metrics=[
            ResponseRelevancy(),
            FactualCorrectness(mode="recall"),
        ],  # 与 RAG 组同口径才能对比
        llm=llm,
        embeddings=emb,
        run_config=run_cfg,
        show_progress=False,
        raise_exceptions=False,
    )
    out["norag"] = _columns(res)
    return out


def _columns(res) -> dict[str, list[float | None]]:
    df = res.to_pandas()
    skip = {
        "user_input",
        "retrieved_contexts",
        "response",
        "reference",
        "reference_contexts",
    }
    cols: dict[str, list[float | None]] = {}
    for c in df.columns:
        if c in skip:
            continue
        key = c.replace("(mode=recall)", "_recall").replace("(mode=f1)", "_f1")
        cols[key] = [
            None
            if (v is None or (isinstance(v, float) and math.isnan(v)))
            else float(v)
            for v in df[c]
        ]
    return cols


# ── 3. 统计 ───────────────────────────────────────────────────────────


def _clean(xs):
    return [x for x in xs if x is not None]


def mean_ci(
    xs: list[float | None], n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    v = _clean(xs)
    nan_rate = round(1 - len(v) / len(xs), 3) if xs else None
    if not v:
        return {"mean": None, "ci95": None, "n": 0, "nan_rate": nan_rate}
    m = sum(v) / len(v)
    if len(v) < 2:
        return {"mean": round(m, 3), "ci95": None, "n": len(v), "nan_rate": nan_rate}
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(n_boot))
    return {
        "mean": round(m, 3),
        "ci95": [
            round(boots[int(0.025 * n_boot)], 3),
            round(boots[int(0.975 * n_boot)], 3),
        ],
        "n": len(v),
        "nan_rate": nan_rate,
    }


def judge_variance(a: list[float | None], b: list[float | None]) -> dict[str, Any]:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return {"mean_abs_diff": None, "max_abs_diff": None, "n": 0}
    diffs = [abs(x - y) for x, y in pairs]
    return {
        "mean_abs_diff": round(sum(diffs) / len(diffs), 3),
        "max_abs_diff": round(max(diffs), 3),
        "n": len(pairs),
    }


def summarize(
    rows, runs: list[dict[str, dict[str, Any]]], judge_model: str
) -> dict[str, Any]:
    cit_rates = [r["citations"]["valid_rate"] for r in rows]
    summary: dict[str, Any] = {
        "judge_model": judge_model,
        "gen_model": rows[0].get("_gen_model", GEN_MODEL),
        "n_questions": len(rows),
        "citation_valid_rate": mean_ci(cit_rates),
        "citation_no_citation_rate": round(
            sum(1 for r in rows if not r["citations"]["cited"]) / len(rows), 3
        ),
        "citation_invalid_total": sum(len(r["citations"]["invalid"]) for r in rows),
        "retrieval_hit@4": round(
            sum(1 for r in rows if r["retrieval_hit_rank"]) / len(rows), 3
        ),
        "retrieval_empty": sum(1 for r in rows if r["retrieval_status"] != "ok"),
        # relevancy 只在非拒答子集上报（拒答式回答被 RAGAS 判 noncommittal 给 0，见 §8.1）
        "answer_relevancy_non_refusal": refusal_subset_relevancy(rows, runs[0]),
        "arms": {},
        "judge_variance": {},
    }
    for arm in ("rag", "norag"):
        metrics = sorted({m for run in runs for m in run[arm]})
        summary["arms"][arm] = {m: mean_ci(runs[0][arm].get(m, [])) for m in metrics}
        if len(runs) > 1:
            summary["judge_variance"][arm] = {
                m: judge_variance(runs[0][arm].get(m, []), runs[1][arm].get(m, []))
                for m in metrics
            }
    return summary


def render_md(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    L = [
        "# 财报 RAG 回答层评测报告（RAGAS）",
        "",
        f"- 时间：{rep['created_at']}",
        f"- 回答生成：`{s['gen_model']}`（与线上 agent 相同），检索 vector_c512 · 默认阈值 · k={rep['k']}",
        f"- 裁判模型：`{s['judge_model']}`（temperature=0，与生成模型不同）；嵌入：`{rep['embed_model']}`（本地 Ollama）",
        f"- 版本：ragas {rep['versions']['ragas']} · llama-index {rep['versions']['llama_index']}",
        f"- 题目：{s['n_questions']} 道可回答题（人工复核 {rep['review_rounds']} 次）；裁判打分 {rep['judge_runs']} 次",
        "",
        "## 确定性指标（不依赖裁判）",
        "",
        f"- 引用有效率：{_fmt(s['citation_valid_rate'])}（有引用的回答中，引用编号全部来自本次检索的比例）",
        f"- 没有任何引用的回答：{s['citation_no_citation_rate']}",
        f"- 无效引用编号总数：{s['citation_invalid_total']}",
        f"- 检索命中（hit@4，与 Eval/rag_eval 口径一致）：{s['retrieval_hit@4']}；检索返回资料不足：{s['retrieval_empty']} 题",
        "",
        "## RAGAS 指标（均值 [95% bootstrap CI]，NaN 不计入均值）",
        "",
        "| 指标 | 有证据（RAG） | 无证据（对照） | 说明 |",
        "|---|---|---|---|",
    ]
    notes = {
        "faithfulness": "回答中的陈述能否被检索到的证据推出（只对 RAG 组有意义）",
        "answer_relevancy": "回答是否切题（由回答反推问题，再与原问题比较）",
        "context_recall": "参考答案的信息是否被检索结果覆盖（只对 RAG 组有意义）",
        "factual_correctness_recall": "参考答案中的事实有多少被回答覆盖（recall 模式，不惩罚回答里多出的内容）",
    }
    rag, nor = s["arms"]["rag"], s["arms"]["norag"]
    for m in (
        "faithfulness",
        "answer_relevancy",
        "context_recall",
        "factual_correctness_recall",
    ):
        a = rag.get(m)
        b = nor.get(m)
        L.append(f"| {m} | {_fmt(a)} | {_fmt(b) if b else '—'} | {notes[m]} |")
    nan_txt = "；".join(
        f"{arm}.{m} {v['nan_rate']}"
        for arm in ("rag", "norag")
        for m, v in s["arms"][arm].items()
        if v.get("nan_rate")
    )
    L += ["", "NaN 比例（解析失败或无法计算）：" + (nan_txt or "0")]
    nr = s.get("answer_relevancy_non_refusal")
    if nr:
        L += [
            "",
            f"**answer_relevancy（非拒答子集）**：有证据 {_fmt(nr.get('rag'))} vs 无证据 {_fmt(nr.get('norag'))}"
            f"（各剔除拒答式回答 {nr.get('excluded_rag')}/{nr.get('excluded_norag')} 题；拒答行为由检索层拒答指标衡量，"
            "该指标把诚实拒答判为 noncommittal 给 0 分，见 §8.1 消融）。",
            f"**faithfulness（非拒答子集）**：{_fmt(nr.get('faithfulness_rag'))}"
            f"（剔除拒答式回答 {nr.get('excluded_faithfulness_rag')} 题；拒答句无事实主张，判 0 属指标伪影）。",
        ]

    if s["judge_variance"]:
        L += [
            "",
            "## 裁判波动（同一批回答打分两次）",
            "",
            "| 组 | 指标 | 平均绝对差 | 最大绝对差 | 两次均有值的题数 |",
            "|---|---|---|---|---|",
        ]
        for arm, metrics in s["judge_variance"].items():
            for m, v in metrics.items():
                if v.get("mean_abs_diff") is None:
                    continue
                L.append(
                    f"| {arm} | {m} | {v['mean_abs_diff']} | {v['max_abs_diff']} | {v['n']} |"
                )

    L += ["", "## 口径与局限", ""]
    L += [f"- {x}" for x in rep["limitations"]]
    return "\n".join(L) + "\n"


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, dict):
        if v.get("mean") is None:
            return "—"
        ci = f" [{v['ci95'][0]}, {v['ci95'][1]}]" if v.get("ci95") else ""
        return f"{v['mean']}{ci}"
    return str(v)


# ── 入口 ─────────────────────────────────────────────────────────────


def run(
    golden_path: Path,
    regen: bool,
    gen_model: str,
    judge_model: str,
    judge_runs: int,
    k: int,
    workers: int,
    score_workers: int = 16,
) -> Path:
    import llama_index.core
    import ragas

    from RAG.build_index import index_dir

    data = load_or_generate(golden_path, regen, gen_model, k, workers)
    rows = data["rows"]
    for r in rows:
        r["_gen_model"] = data["gen_model"]
    runs = []
    for i in range(judge_runs):
        t0 = time.time()
        print(f"RAGAS 打分第 {i + 1}/{judge_runs} 次（裁判 {judge_model}）…")
        runs.append(score_once(rows, judge_model, score_workers))
        print(f"  完成，用时 {time.time() - t0:.0f}s")

    golden = json.loads(golden_path.read_text())
    summary = summarize(rows, runs, judge_model)
    rep = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "k": k,
        "embed_model": json.loads((index_dir(512) / "manifest.json").read_text())[
            "embed_model"
        ],
        "golden": {
            "path": str(golden_path),
            "version": golden["version"],
            "generator": golden["generator"],
        },
        "reviewed": sum(
            q.get("reviewed", False)
            for q in golden["questions"]
            if q["kind"] == "in_scope"
        ),
        "review_rounds": golden.get("review_rounds", 0),
        "judge_runs": judge_runs,
        "versions": {
            "ragas": ragas.__version__,
            "llama_index": llama_index.core.__version__,
        },
        "cache_key": data.get("cache_key"),
        "summary": summary,
        "per_question": [
            {
                "id": r["id"],
                "lang": r["lang"],
                "question": r["question"],
                "reference": r["reference"],
                "retrieval_hit_rank": r["retrieval_hit_rank"],
                "citations": r["citations"],
                "rag_answer": r["rag_answer"],
                "norag_answer": r["norag_answer"],
                # 每次打分的逐题结果：scores_by_run[run][arm][metric]
                "scores_by_run": [
                    {arm: {m: v[i] for m, v in run[arm].items()} for arm in run}
                    for run in runs
                ],
            }
            for i, r in enumerate(rows)
        ],
        "limitations": [
            f"样本 {len(rows)} 题，置信区间很宽；差异小于区间宽度的比较只能看作趋势。",
            f"题目由 {golden['generator']} 依据单段落生成，偏向单段可答的事实题；"
            f"人工复核 {golden.get('review_rounds', 0)} 轮，其中逐题判定合格 "
            f"{sum(q.get('reviewed', False) for q in golden['questions'] if q['kind'] == 'in_scope')} 题"
            f"（未被逐题判定合格的题目仍可能不合格，只是未经人工确认）。",
            "裁判模型是另一个云端模型，仍然是 LLM 打分：分数会随裁判版本变化，因此报告中记录了裁判名称与两次打分的波动。",
            "faithfulness 只检查回答是否被检索到的证据支持，不检查证据本身是否正确；参考答案只有一句原文，FactualCorrectness 会因为回答多说了几句正确内容而被扣分。",
            "无证据对照组的 FactualCorrectness 反映的是模型的记忆能力，它对未收录的年报细节（如具体数字）本来就不可能答对。",
        ],
    }
    out = REPORTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=str)
    )
    (out / "report.md").write_text(render_md(rep))
    print(f"\n报告 → {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="财报 RAG 回答层评测（RAGAS）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="生成（有缓存则跳过）、打分、出报告")
    r.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    r.add_argument("--regen", action="store_true", help="忽略缓存重新生成回答")
    r.add_argument("--gen-model", default=GEN_MODEL)
    r.add_argument("--judge-model", default=DEFAULT_JUDGE)
    r.add_argument("--judge-runs", type=int, default=2)
    r.add_argument("--k", type=int, default=K)
    r.add_argument("--workers", type=int, default=6, help="回答生成并发")
    r.add_argument("--score-workers", type=int, default=16, help="RAGAS 打分并发")
    a = ap.parse_args()
    run(
        a.golden,
        a.regen,
        a.gen_model,
        a.judge_model,
        a.judge_runs,
        a.k,
        a.workers,
        a.score_workers,
    )


if __name__ == "__main__":
    main()
