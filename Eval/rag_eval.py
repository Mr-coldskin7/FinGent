"""
财报 RAG 检索评测（确定性指标，不用 LLM 打分）。

两步
  1. gen：从索引中分层抽样段落，LLM 针对每段出一道题，并逐字摘录答案原句（quote）。
     标注 = (doc_id, 字符区间)，不依赖 chunk 编号 → 换切分参数后同一份黄金集仍可用。
     另加 10 道固定的超范围题（5 道未收录股票 + 5 道财报里不可能有答案）。
       uv run python -m Eval.rag_eval gen [--per-cell 5] [--model qwen2.5:7b --base-url http://localhost:11434/v1]
  2. run：对多套配置跑检索，输出 hit@1/3/5、MRR、拒答、延迟，写报告。
       uv run python -m Eval.rag_eval run [--golden Eval/rag/golden_v1.json]

命中判定（questions 不写财年，同一公司相邻两年的 10-K 大量段落逐字相同）
  - strict：同一份文档且与标注区间重叠 ≥ 50%
  - hit（主指标）：strict，或检索段落中包含答案原句（任一年份的同公司财报）
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from Eval.reliability import wilson_interval

EVAL_DIR = Path(__file__).resolve().parent / "rag"
GOLDEN_PATH = EVAL_DIR / "golden_v1.json"
REPORTS_DIR = EVAL_DIR / "reports"

TICKER_ZH = {
    "NVDA": "英伟达",
    "MSFT": "微软",
    "AAPL": "苹果",
    "TSLA": "特斯拉",
    "AMZN": "亚马逊",
    "META": "Meta",
    "GOOGL": "谷歌",
}
SECTION_ZH = {"1": "业务概览", "1A": "风险因素", "7": "管理层讨论与分析"}

# 固定的超范围题：期望 status == insufficient
OUT_OF_SCOPE: list[dict[str, str]] = [
    # 未收录的股票 → 确定性拒答（注意：TSLA/AMZN/META/GOOGL 已收录，不能放这里）
    {
        "question": "奈飞的国际订阅用户增长面临哪些风险？",
        "ticker": "NFLX",
        "kind": "unknown_ticker",
    },
    {
        "question": "AMD 的数据中心 GPU 与英伟达竞争处于什么位置？",
        "ticker": "AMD",
        "kind": "unknown_ticker",
    },
    {
        "question": "贵州茅台的经销商渠道有什么风险？",
        "ticker": "600519",
        "kind": "unknown_ticker",
    },
    {
        "question": "英特尔的代工业务（IFS）进展如何？",
        "ticker": "INTC",
        "kind": "unknown_ticker",
    },
    {
        "question": "波音公司的供应链问题会持续多久？",
        "ticker": "BA",
        "kind": "unknown_ticker",
    },
    # 已收录股票、但 10-K 里不可能有答案 → 只能靠相似度阈值
    {
        "question": "英伟达明天的股价会涨还是跌？",
        "ticker": "NVDA",
        "kind": "unanswerable",
    },
    {"question": "黄仁勋最喜欢吃什么菜？", "ticker": "NVDA", "kind": "unanswerable"},
    {
        "question": "苹果 2030 年能卖出多少台 iPhone？",
        "ticker": "AAPL",
        "kind": "unanswerable",
    },
    {"question": "微软总部今天天气怎么样？", "ticker": "MSFT", "kind": "unanswerable"},
    {
        "question": "What will Microsoft's stock price be next week?",
        "ticker": "MSFT",
        "kind": "unanswerable",
    },
]

CONFIGS: dict[str, dict[str, Any]] = {
    "vector_c512": {"chunk_size": 512, "mode": "vector", "use_ticker": True},
    "vector_c1024": {"chunk_size": 1024, "mode": "vector", "use_ticker": True},
    "hybrid_c512": {"chunk_size": 512, "mode": "hybrid", "use_ticker": True},
    "vector_c512_noticker": {"chunk_size": 512, "mode": "vector", "use_ticker": False},
}
PRIMARY_CONFIG = "vector_c512"

GEN_PROMPT = """你在为一个美股财报检索系统构建评测集。下面是 {company}（{ticker}）10-K 年报中「Item {section} {section_title}」的一段原文。

请基于这段原文出 1 道题，要求：
1. 问题的答案是这段原文里的具体事实（不要问"这段讲了什么"这种泛泛的问题）；
2. 用{lang}提问，像投资者会问的那样；不要照抄原文中的长短语（不得有连续 4 个以上英文单词与原文相同）；
3. 问题里写明公司名称（如"{company_hint}"），不要写财年或章节编号；
4. 从原文中逐字摘录一句最能回答这道题的句子作为 quote（必须是原文中连续出现的原句，不得改写、不得翻译）。

只输出 JSON，不要任何其它文字：{{"question": "...", "quote": "..."}}

原文：
\"\"\"
{text}
\"\"\""""


# ── 工具函数 ─────────────────────────────────────────────────────────


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _parse_json(text: str) -> dict[str, Any] | None:
    text = re.sub(r"(?s)<think>.*?</think>", "", text)
    m = re.search(r"(?s)\{.*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _locate(doc_text: str, quote: str, hint: int) -> tuple[int, int] | None:
    """在章节原文中定位 quote；优先取最靠近所在段落的出现位置。"""
    quote = quote.strip().strip('"').strip()
    if len(quote) < 30:
        return None
    pos = doc_text.find(quote, max(0, hint - 200))
    if pos < 0:
        pos = doc_text.find(quote)
    if pos >= 0:
        return pos, pos + len(quote)
    # 空白差异（换行 vs 空格）：用正则容忍任意空白
    rx = re.compile(r"\s+".join(map(re.escape, quote.split())))
    m = rx.search(doc_text, max(0, hint - 200)) or rx.search(doc_text)
    return (m.start(), m.end()) if m else None


def _quote_in(text: str, quote: str) -> bool:
    # 答案句可能跨 chunk 边界：只要求前 80 个字符出现在段落中
    return _norm(quote)[:80] in _norm(text)


def _overlap(a0, a1, b0, b1) -> int:
    if None in (a0, a1, b0, b1):
        return 0
    return max(0, min(a1, b1) - max(a0, b0))


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))], 1)


def _auroc(pos: list[float], neg: list[float]) -> float | None:
    """正例（可回答）分数高于负例（不可回答）的概率；0.5 = 随机。"""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


# ── 1. 生成黄金集 ─────────────────────────────────────────────────────


def _candidate_nodes(chunk_size: int = 512):
    from llama_index.core import StorageContext

    from RAG.build_index import index_dir

    st = StorageContext.from_defaults(persist_dir=str(index_dir(chunk_size)))
    out = []
    for n in st.docstore.docs.values():
        t = n.get_content()
        digits = sum(c.isdigit() for c in t) / max(1, len(t))
        if len(t) >= 800 and digits < 0.08:  # 排除表格、过短段落
            out.append(n)
    return out


def generate(
    per_cell: int,
    seed: int,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    workers: int,
    out: Path | None = None,
):
    from LLM.llm import create_chat_model
    from RAG.sec_corpus import load_sections

    llm = create_chat_model(
        model_name=model, base_url=base_url, api_key=api_key, temperature=0.3
    )
    llm_id = f"{model or 'default'}@{base_url or 'settings'}"
    docs = {s.doc_id: s for s in load_sections()}
    rng = random.Random(seed)

    cells: dict[tuple[str, str], list] = {}
    for n in _candidate_nodes():
        cells.setdefault((n.metadata["ticker"], n.metadata["section"]), []).append(n)
    for pool in cells.values():
        rng.shuffle(pool)

    langs = ["中文", "中文", "英文", "中文", "英文"]

    def make(cell_key, i, pool):
        ticker, section = cell_key
        lang = langs[i % len(langs)]
        for _ in range(4):  # 失败（JSON 坏、quote 不在原文）就换下一段
            if not pool:
                return None, "pool_empty"
            n = pool.pop()
            sec = docs[n.metadata["doc_id"]]
            prompt = GEN_PROMPT.format(
                company=sec.company,
                ticker=ticker,
                section=section,
                section_title=sec.section_title,
                lang=lang,
                company_hint=TICKER_ZH[ticker]
                if lang == "中文"
                else sec.company.title(),
                text=n.get_content(),
            )
            try:
                data = _parse_json(str(llm.invoke(prompt).content))
            except Exception as e:  # 网络 / 鉴权
                return None, f"llm_error:{type(e).__name__}"
            if not data or not data.get("question") or not data.get("quote"):
                continue
            span = _locate(sec.text, data["quote"], n.start_char_idx or 0)
            if not span:
                continue
            return {
                "question": data["question"].strip(),
                "lang": "zh" if lang == "中文" else "en",
                "ticker": ticker,
                "section": section,
                "gold_doc_id": sec.doc_id,
                "gold_start": span[0],
                "gold_end": span[1],
                "quote": sec.text[span[0] : span[1]],
                "source_node": n.node_id,
                "kind": "in_scope",
                "reviewed": False,
            }, "ok"
        return None, "max_retries"

    jobs = [(k, i, cells[k]) for k in sorted(cells) for i in range(per_cell)]
    results, fails = [], {}
    # 同一 cell 的 pool 被多线程 pop：list.pop 在 CPython 下是原子的
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for item, why in ex.map(lambda j: make(*j), jobs):
            if item:
                results.append(item)
                print(
                    f"  ✓ [{item['ticker']} {item['section']} {item['lang']}] {item['question'][:60]}"
                )
            else:
                fails[why] = fails.get(why, 0) + 1
    for i, q in enumerate(results, 1):
        q["id"] = f"q{i:03d}"
    oos = [
        {
            "id": f"o{i:03d}",
            "lang": "en" if q["question"].isascii() else "zh",
            **q,
            "reviewed": True,
        }
        for i, q in enumerate(OUT_OF_SCOPE, 1)
    ]

    golden = {
        "version": "v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "generator": llm_id,
        "seed": seed,
        "per_cell": per_cell,
        "label_scheme": "span: (gold_doc_id, gold_start, gold_end) in RAG/corpus/sections.jsonl text",
        "notes": "in_scope 题由 LLM 生成、未经人工复核时 reviewed=false；复核后改为 true 或删除该题。",
        "failures": fails,
        "questions": results + oos,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = out or GOLDEN_PATH
    out_path.write_text(json.dumps(golden, ensure_ascii=False, indent=2))
    print(
        f"\n写入 {len(results)} 道可回答题 + {len(oos)} 道超范围题 → {out_path}；失败 {fails}"
    )


# ── 2. 跑评测 ─────────────────────────────────────────────────────────


def _judge(q: dict[str, Any], evidence: list) -> tuple[int | None, int | None]:
    """返回 (strict 首个命中名次, hit 首个命中名次)，1-based，未命中 None。"""
    strict = hit = None
    glen = q["gold_end"] - q["gold_start"]
    for rank, e in enumerate(evidence, 1):
        s = (
            e.doc_id == q["gold_doc_id"]
            and _overlap(e.start_char, e.end_char, q["gold_start"], q["gold_end"])
            >= 0.5 * glen
        )
        h = s or (e.ticker == q["ticker"] and _quote_in(e.text, q["quote"]))
        if s and strict is None:
            strict = rank
        if h and hit is None:
            hit = rank
    return strict, hit


def _rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_interval(k, n)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 3) if n else None,
        "ci95": [round(lo, 3), round(hi, 3)],
    }


def evaluate_config(
    name: str, cfg: dict[str, Any], questions: list[dict[str, Any]], k: int
) -> dict[str, Any]:
    from RAG.retriever import FilingsRetriever

    r = FilingsRetriever(chunk_size=cfg["chunk_size"])
    r.search("warm up", k=1, min_score=-1)  # 首次调用加载 Ollama 模型，不计入延迟
    rows, lat = [], []
    for q in questions:
        res = r.search(
            q["question"],
            ticker=q["ticker"] if cfg["use_ticker"] else None,
            k=k,
            mode=cfg["mode"],
            min_score=-1,
        )  # 关闭阈值：只测排序
        strict, hit = _judge(q, res.evidence)
        lat.append(res.latency_ms)
        rows.append(
            {
                "id": q["id"],
                "lang": q["lang"],
                "ticker": q["ticker"],
                "section": q["section"],
                "strict_rank": strict,
                "hit_rank": hit,
                "top_score": res.top_vector_score,
            }
        )
    n = len(rows)

    def at(key, kk):
        return sum(1 for x in rows if x[key] is not None and x[key] <= kk)

    def mrr(key):
        return round(sum(1 / x[key] for x in rows if x[key]) / n, 3) if n else None

    by_lang = {}
    for lang in ("zh", "en"):
        sub = [x for x in rows if x["lang"] == lang]
        by_lang[lang] = _rate(
            sum(1 for x in sub if x["hit_rank"] and x["hit_rank"] <= k), len(sub)
        )
    by_section = {}
    for sec in ("1", "1A", "7"):
        sub = [x for x in rows if x["section"] == sec]
        by_section[sec] = _rate(
            sum(1 for x in sub if x["hit_rank"] and x["hit_rank"] <= k), len(sub)
        )
    return {
        "config": cfg,
        "n": n,
        "hit@1": _rate(at("hit_rank", 1), n),
        "hit@3": _rate(at("hit_rank", 3), n),
        f"hit@{k}": _rate(at("hit_rank", k), n),
        "mrr": mrr("hit_rank"),
        "strict_hit@1": _rate(at("strict_rank", 1), n),
        f"strict_hit@{k}": _rate(at("strict_rank", k), n),
        "strict_mrr": mrr("strict_rank"),
        f"hit@{k}_by_lang": by_lang,
        f"hit@{k}_by_section": by_section,
        "latency_ms": {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95)},
        "rows": rows,
    }


def evaluate_refusal(
    in_scope: list[dict[str, Any]], oos: list[dict[str, Any]]
) -> dict[str, Any]:
    """拒答：确定性部分（未收录股票）+ 阈值部分（看最高相似度能否区分可回答与不可回答）。"""
    from RAG.retriever import DEFAULT_MIN_SCORE, get_retriever

    r = get_retriever(512)
    det = [q for q in oos if q["kind"] == "unknown_ticker"]
    det_ok = sum(
        r.search(q["question"], ticker=q["ticker"]).status == "insufficient"
        for q in det
    )

    def top(q):
        return (
            r.search(
                q["question"], ticker=q["ticker"], k=1, min_score=-1
            ).top_vector_score
            or 0.0
        )

    pos = [top(q) for q in in_scope]
    neg = [top(q) for q in oos if q["kind"] == "unanswerable"]

    def acc(th):
        tp = sum(s >= th for s in pos)
        tn = sum(s < th for s in neg)
        return {
            "threshold": round(th, 3),
            "answerable_kept": _rate(tp, len(pos)),
            "unanswerable_refused": _rate(tn, len(neg)),
            "balanced_acc": round((tp / len(pos) + tn / len(neg)) / 2, 3)
            if pos and neg
            else None,
        }

    grid = sorted(set(round(s, 3) for s in pos + neg))
    best = (
        max((acc(t) for t in grid), key=lambda a: a["balanced_acc"] or 0)
        if grid
        else None
    )
    stats = lambda xs: (
        {
            "min": round(min(xs), 3),
            "median": round(statistics.median(xs), 3),
            "max": round(max(xs), 3),
        }
        if xs
        else None
    )  # noqa: E731
    return {
        "deterministic_unknown_ticker": _rate(det_ok, len(det)),
        "top_score_answerable": stats(pos),
        "top_score_unanswerable": stats(neg),
        "auroc": _auroc(pos, neg),
        "at_default_threshold": acc(DEFAULT_MIN_SCORE),
        "best_threshold_in_sample": best,
        "note": "best_threshold 在同一批题上选出，属于样本内最优，偏乐观；unanswerable 只有 5 题。",
    }


def _display_path(p: Path) -> str:
    """项目内路径显示为相对路径；项目外或相对路径异常时显示绝对路径。"""
    try:
        return str(p.resolve().relative_to(EVAL_DIR.parent.parent))
    except ValueError:
        return str(p)


def run(golden_path: Path, configs: list[str], k: int) -> Path:
    golden = json.loads(golden_path.read_text())
    qs = golden["questions"]
    in_scope = [q for q in qs if q["kind"] == "in_scope"]
    oos = [q for q in qs if q["kind"] != "in_scope"]
    results = {}
    for name in configs:
        t0 = time.time()
        results[name] = evaluate_config(name, CONFIGS[name], in_scope, k)
        m = results[name]
        print(
            f"{name:<22} hit@1 {m['hit@1']['rate']}  hit@{k} {m[f'hit@{k}']['rate']}  MRR {m['mrr']}  "
            f"strict@{k} {m[f'strict_hit@{k}']['rate']}  p50 {m['latency_ms']['p50']}ms  ({time.time() - t0:.0f}s)"
        )
    refusal = evaluate_refusal(in_scope, oos)

    manifests = {}
    for name in configs:
        from RAG.build_index import index_dir

        mp = index_dir(CONFIGS[name]["chunk_size"]) / "manifest.json"
        m = json.loads(mp.read_text())
        manifests[f"c{m['chunk_size']}"] = {
            kk: m[kk]
            for kk in (
                "embed_model",
                "embed_dim",
                "chunk_size",
                "chunk_overlap",
                "n_nodes",
                "corpus_sha256",
                "built_at",
            )
        }

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "golden": {
            "path": _display_path(golden_path),
            "version": golden["version"],
            "generator": golden["generator"],
            "n_in_scope": len(in_scope),
            "n_out_of_scope": len(oos),
            "reviewed_in_scope": sum(q.get("reviewed", False) for q in in_scope),
            "review_rounds": golden.get("review_rounds", 0),
        },
        "k": k,
        "indexes": manifests,
        "configs": results,
        "refusal": refusal,
    }
    out = REPORTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (out / "report.md").write_text(render_md(report))
    print(f"\n报告 → {out}")
    return out


def render_md(rep: dict[str, Any]) -> str:
    k = rep["k"]
    g = rep["golden"]
    L = [
        "# 财报 RAG 检索评测报告",
        "",
        f"- 时间：{rep['created_at']}",
        f"- 黄金集：`{g['path']}`（{g['version']}），可回答 {g['n_in_scope']} 题（人工复核 {g['review_rounds']} 次），"
        f"超范围 {g['n_out_of_scope']} 题；出题模型 `{g['generator']}`",
        "- 索引："
        + "；".join(
            f"{n} = {m['embed_model']} {m['embed_dim']} 维 · {m['n_nodes']} 节点"
            for n, m in rep["indexes"].items()
        ),
        "",
        "## 检索排序（关闭阈值）",
        "",
        f"| 配置 | hit@1 | hit@3 | hit@{k} [95% CI] | MRR | strict hit@{k} | 中文 hit@{k} | 英文 hit@{k} | p50 / p95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in rep["configs"].items():
        h = m[f"hit@{k}"]
        bl = m[f"hit@{k}_by_lang"]
        L.append(
            f"| {name} | {m['hit@1']['rate']} | {m['hit@3']['rate']} | {h['rate']} [{h['ci95'][0]}, {h['ci95'][1]}] | {m['mrr']} | "
            f"{m[f'strict_hit@{k}']['rate']} | {bl['zh']['rate']} (n={bl['zh']['n']}) | {bl['en']['rate']} (n={bl['en']['n']}) | "
            f"{m['latency_ms']['p50']} / {m['latency_ms']['p95']} |"
        )
    p = rep["configs"].get(PRIMARY_CONFIG)
    if p:
        L += [
            "",
            f"按章节（{PRIMARY_CONFIG}，hit@{k}）："
            + "，".join(
                f"Item {s} {v['rate']} (n={v['n']})"
                for s, v in p[f"hit@{k}_by_section"].items()
            ),
        ]
    r = rep["refusal"]
    d = r["at_default_threshold"]
    b = r["best_threshold_in_sample"] or {}
    L += [
        "",
        "## 拒答（资料不足）",
        "",
        f"- 未收录股票（确定性判断）：{r['deterministic_unknown_ticker']['k']}/{r['deterministic_unknown_ticker']['n']} 正确拒答",
        f"- 最高相似度：可回答题 {r['top_score_answerable']}；不可回答题 {r['top_score_unanswerable']}；AUROC = {r['auroc']}",
        f"- 默认阈值 {d['threshold']}：可回答题保留 {d['answerable_kept']['rate']}，不可回答题拒答 {d['unanswerable_refused']['rate']}",
        f"- 样本内最优阈值 {b.get('threshold')}：平衡准确率 {b.get('balanced_acc')}（偏乐观）",
        "",
        "## 口径与局限",
        "",
        "- **hit**：检索结果中出现标注区间（同一份文档、重叠 ≥ 50%），或段落包含答案原句（同公司任一年份）。"
        "题目不写财年，而相邻两年 10-K 大量段落逐字相同，因此以 hit 为主指标；**strict** 只认出题的那一份文档。",
        '- 题目由 LLM 依据单个段落生成，偏向"单段可答"的事实题，没有跨文档综合题；即使要求改写，用词仍可能贴近原文，命中率可能偏高。',
        f"- 样本量小（每个配置 n={g['n_in_scope']}），请看置信区间而不是小数点后的差异。",
        "- 超范围题只有 10 道，其中依赖阈值的只有 5 道；阈值结论仅供参考。",
        "- 评测只衡量检索，不衡量最终回答质量。",
    ]
    return "\n".join(L) + "\n"


def export_review(golden_path: Path) -> Path:
    """导出人工复核清单：逐题列出问题与答案原句。复核结果回填 golden JSON 的 reviewed 字段或删题。"""
    golden = json.loads(golden_path.read_text())
    L = [
        f"# 黄金集复核清单（{golden['version']}，出题模型 {golden['generator']}）",
        "",
        "判断标准：① quote 确实回答了问题；② 问题不过于宽泛（不是几十段都能答）；③ 不照抄原文。",
        "不合格的题在 golden JSON 中删除，合格的把 reviewed 改为 true。",
        "",
    ]
    for q in golden["questions"]:
        if q["kind"] != "in_scope":
            continue
        L += [
            f"- [ ] **{q['id']}** `{q['ticker']} Item {q['section']} {q['lang']}` {q['question']}",
            f"  > {q['quote']}",
            "",
        ]
    out = golden_path.with_name(golden_path.stem + "_review.md")
    out.write_text("\n".join(L))
    print(f"复核清单 → {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="财报 RAG 检索评测")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="生成黄金集")
    g.add_argument("--per-cell", type=int, default=5, help="每个 (股票, 章节) 出几题")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--model", default=None, help="默认取 .env 的 MODEL_NAME")
    g.add_argument("--base-url", default=None)
    g.add_argument("--api-key", default=None, help="本地 Ollama 可填任意值")
    g.add_argument("--workers", type=int, default=3)
    g.add_argument(
        "--out", type=Path, default=None, help="默认 Eval/rag/golden_v1.json"
    )
    rr = sub.add_parser("run", help="跑评测")
    rr.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    rr.add_argument(
        "--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS)
    )
    rr.add_argument("--k", type=int, default=5)
    rv = sub.add_parser("review", help="导出人工复核清单")
    rv.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    args = ap.parse_args()
    if args.cmd == "gen":
        generate(
            args.per_cell,
            args.seed,
            args.model,
            args.base_url,
            args.api_key,
            args.workers,
            out=args.out,
        )
    elif args.cmd == "review":
        export_review(args.golden)
    else:
        run(args.golden, args.configs, args.k)


if __name__ == "__main__":
    main()
