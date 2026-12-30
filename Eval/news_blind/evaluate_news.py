"""Evaluate the frozen news pool. Offline unless a model run is explicitly requested."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Eval.news_blind.prepare_pool import (
    HERE,
    ROOT,
    FIELDS,
    ANNOTATIONS,
    Row,
    audit,
    blind_sheet,
    digest,
    dump,
    instant,
    normalize,
    read,
    symbols,
)
from Eval.news_blind.judge import LOCAL_CACHE, Verdict, cached, group_articles
from Sentinel.news_monitor import match_risk_keywords

LEVELS = ("NONE", "LOW", "MEDIUM", "HIGH")
REPORT = HERE / "news_eval_report.json"
PUBLIC = ROOT / "Frontend/public/eval-news.json"
SEED = ROOT / "Frontend/src/site/eval-seed.json"


def positive(level: str) -> bool:
    return level in ("MEDIUM", "HIGH")


def labels(path: Path, items: list[Row], *, gold: bool = False) -> list[Row]:
    raw = read(path)
    rows = raw["samples"] if isinstance(raw, dict) else raw
    index = {row["sample_id"]: row for row in rows}
    if len(rows) != len(items) or set(index) != {r["sample_id"] for r in items}:
        raise ValueError("Duplicate, missing or unknown label IDs")
    result = []
    for src in items:
        sid = src["sample_id"]
        row = index[sid].copy()
        if "queried_symbols" in row:
            row["queried_symbols"] = symbols(row["queried_symbols"])
        if any(k in row and row[k] != src[k] for k in FIELDS):
            raise ValueError(f"{sid}: modified source field")
        level = str(row.get("gold_risk_level", "")).strip().upper()
        if level not in LEVELS:
            raise ValueError(f"{sid}: missing or invalid grade")
        if gold:
            result.append({"sample_id": sid, "gold_risk_level": level})
            continue
        rel = row.get("is_relevant")
        if isinstance(rel, str):
            rel = {"true": True, "false": False}.get(rel.strip().lower())
        sentiment = str(row.get("sentiment", "")).strip().lower()
        if not isinstance(rel, bool) or sentiment not in (
            "bullish",
            "bearish",
            "neutral",
        ):
            raise ValueError(f"{sid}: invalid relevance or sentiment")
        if any(
            not isinstance(row.get(k), str) or not row[k].strip()
            for k in ("duplicate_group", "annotator_note")
        ):
            raise ValueError(f"{sid}: missing group or rationale")
        result.append(
            dict(
                sample_id=sid,
                gold_risk_level=level,
                is_relevant=rel,
                sentiment=sentiment,
                duplicate_group=row["duplicate_group"].strip(),
            )
        )
    return result


def ratio(a: int, b: int) -> float | None:
    return round(a / b, 6) if b else None


def confusion(truth: list[bool], pred: list[bool]) -> Row:
    matrix = dict(tp=0, fp=0, fn=0, tn=0)
    for actual, alert in zip(truth, pred, strict=True):
        matrix[("t" if actual == alert else "f") + ("p" if alert else "n")] += 1
    tp, fp, fn, tn = matrix.values()
    return dict(
        matrix=matrix,
        false_positive_rate=ratio(fp, fp + tn),
        false_negative_rate=ratio(fn, fn + tp),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
    )


def agreement(b: list[Row], c: list[Row]) -> Row:
    n = len(c)
    pairs = list(zip(b, c, strict=True))
    binary = [
        (positive(x["gold_risk_level"]), positive(y["gold_risk_level"]))
        for x, y in pairs
    ]
    same = sum(x == y for x, y in binary)
    nb, nc = sum(x for x, _ in binary), sum(y for _, y in binary)
    chance = nb * nc + (n - nb) * (n - nc)

    def peers(rows: list[Row], row: Row):
        return {
            r["sample_id"]
            for r in rows
            if r["duplicate_group"] == row["duplicate_group"]
        }

    differences = []
    for x, y in pairs:
        fields = [k for k in ANNOTATIONS[:3] if x[k] != y[k]]
        if peers(b, x) != peers(c, y):
            fields.append("duplicate_group")
        if fields:
            differences.append(
                {
                    "sample_id": x["sample_id"],
                    "fields": fields,
                    "b": {k: x[k] for k in fields},
                    "c": {k: y[k] for k in fields},
                }
            )
    return {
        "exact_agreement": ratio(
            sum(x["gold_risk_level"] == y["gold_risk_level"] for x, y in pairs), n
        ),
        "binary_agreement": ratio(same, n),
        "cohen_kappa": ratio(same * n - chance, n * n - chance),
        "disagreements": differences,
    }


def references(
    args: argparse.Namespace, items: list[Row]
) -> tuple[list[Row], Row | None, str]:
    c_path = args.labels or args.labels_c
    c = labels(c_path or HERE / "labels_c.json", items)
    b_path = args.labels_b
    default_b = HERE / "labels_b.json"
    if not b_path and not c_path and default_b.is_file():
        b_path = default_b
    b = labels(b_path, items) if b_path else None
    stats = agreement(b, c) if b else None
    if args.gold:
        return labels(args.gold, items, gold=True), stats, "adjudicated"
    if not b:
        return c, None, "single_draft"
    union = [
        dict(
            sample_id=x["sample_id"],
            gold_risk_level=max(
                x["gold_risk_level"], y["gold_risk_level"], key=LEVELS.index
            ),
        )
        for x, y in zip(b, c, strict=True)
    ]
    return union, stats, "conservative_union"


def stats(values: list[float]) -> Row | None:
    if not values:
        return None
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Invalid elapsed time")
    ordered = sorted(values)
    n = len(values)
    return {
        "n": n,
        "min": ordered[0],
        "p50": ordered[math.ceil(n * 0.5) - 1],
        "p95": ordered[math.ceil(n * 0.95) - 1],
        "max": ordered[-1],
    }


def discovery(item: Row) -> float | None:
    if not item.get("published_at") or not item.get("fetched_at"):
        return None
    seconds = (
        instant(item["fetched_at"]) - instant(item["published_at"])
    ).total_seconds()
    return seconds if seconds >= 0 else None


def deliveries(path: Path | None, items: list[Row]) -> list[float]:
    if not path:
        return []
    ids = {r["sample_id"]: r for r in items}
    times = []
    for entry in read(path):
        if entry.get("channel") != "feishu" or entry.get("status") != "sent":
            continue
        source = ids[entry["sample_id"]]
        detected = instant(source["fetched_at"])
        if entry.get("detected_at") and instant(entry["detected_at"]) != detected:
            raise ValueError("Push log does not match this observation")
        elapsed = instant(entry.get("pushed_at") or entry["sent_at"]) - detected
        times.append(round(elapsed.total_seconds() * 1000, 4))
    return times


def score(
    items: list[Row],
    groups: list[Row],
    truth: list[bool],
    levels: dict[str, str],
    per_symbol: bool,
) -> Row:
    predicted = [positive(levels[r["sample_id"]]) for r in items]
    unique = sum(any(positive(levels[sid]) for sid in g["ids"]) for g in groups)
    raw = (
        sum(
            max(1, len(row["queried_symbols"]))
            for row, hit in zip(items, predicted, strict=True)
            if hit
        )
        if per_symbol
        else unique
    )
    return {
        "raw_alert_count": raw,
        "duplicate_alerts": raw - unique,
        "deduplicated_alerts": unique,
        **confusion(truth, predicted),
    }


def historical() -> Row:
    folder = ROOT / "Eval/risk_blind"
    frozen = read(folder / "evaluation_report.json")
    results = read(folder / "full_results_v1.json")["medium_plus"]
    if any(results[k] != frozen["metrics"][k] for k in results if k != "matrix"):
        raise ValueError("Historical score mismatch")
    return {
        "sample_size": frozen["sample_size"],
        **results,
        "error_cases": frozen["error_cases"],
    }


def evaluate(
    pool: Row,
    reference: list[Row],
    agreement_stats: Row | None,
    mode: str,
    caches: dict[str, Row | None],
    push_ms: list[float],
    recorded: list[float] | None = None,
) -> Row:
    items = pool["samples"]
    groups = group_articles(items)
    predictions: dict[str, dict[str, str]] = {"keyword_rule": {}}
    details = []
    measured = []
    for row in items:
        sid = row["sample_id"]
        text = row["title"] + " " + row["summary"]
        start = time.perf_counter_ns()
        hits, level = match_risk_keywords(text)
        measured.append(round((time.perf_counter_ns() - start) / 1e6, 6))
        predictions["keyword_rule"][sid] = level
        details.append(
            {
                "sample_id": sid,
                "matched_keywords": hits,
                "discovery_sec": discovery(row),
            }
        )
    if recorded is not None:
        if len(recorded) != len(measured):
            raise ValueError("Missing keyword measurements")
        measured = recorded
    processing = {"keyword_rule": stats(measured)}
    for name, cache in caches.items():
        if cache is None:
            processing[name] = None
            continue
        levels = {}
        for response in cache["predictions"]:
            verdict = Verdict.model_validate_json(response["raw"])
            for sid in response["sample_ids"]:
                levels[sid] = verdict.risk_level if verdict.relevant else "NONE"
        predictions[name] = levels
        processing[name] = stats([r["elapsed_ms"] for r in cache["predictions"]])
    truth = [positive(r["gold_risk_level"]) for r in reference]
    methods = {
        name: score(items, groups, truth, pred, name == "keyword_rule")
        for name, pred in predictions.items()
    }
    for ref, detail, ms in zip(reference, details, measured, strict=True):
        sid = detail["sample_id"]
        detail.update(
            gold_risk_level=ref["gold_risk_level"],
            keyword_ms=ms,
            levels={k: v[sid] for k, v in predictions.items()},
        )
    elapsed = [r["discovery_sec"] for r in details if r["discovery_sec"] is not None]
    return {
        "schema_version": "news-v1",
        "meta": {
            "pool_sha256": pool["sha256"],
            "sample_size": len(items),
            "positive_samples": sum(truth),
            "label_mode": mode,
            "reference_sha256": digest(reference),
            "llm_status": "live_cached"
            if caches.get("llm_judge")
            else "pending_live_llm_run",
            "models": {k: v["model"] for k, v in caches.items() if v},
            "events": len(groups),
            "cross_symbol_samples": sum(len(r["queried_symbols"]) > 1 for r in items),
            "lookback_days": pool.get("lookback_days"),
        },
        "agreement": agreement_stats,
        "methods": methods,
        "live_discovery_latency": {
            "unit": "seconds",
            "basis": "fetched_at - published_at",
            "watch_seconds": 900,
            "actions_cron": "*/25 * * * *",
            "excluded": len(items) - len(elapsed),
            "stats": stats(elapsed),
        },
        "analyzer_processing_ms": processing,
        "push_delivery_ms": stats(push_ms),
        "historical": historical(),
        "samples": details,
        "groups": [
            {"sample_ids": g["ids"], "related_symbols": g["related_symbols"]}
            for g in groups
        ],
    }


def public_view(report: Row) -> Row:
    public = {
        k: v for k, v in report.items() if k not in ("samples", "groups", "agreement")
    }
    public["agreement"] = (
        {k: v for k, v in report["agreement"].items() if k != "disagreements"}
        if report["agreement"]
        else None
    )
    public["cases"] = [
        {
            "sample_id": r["sample_id"],
            "reference": r["gold_risk_level"],
            "levels": r["levels"],
            "related_symbols": next(
                g["related_symbols"]
                for g in report["groups"]
                if r["sample_id"] in g["sample_ids"]
            ),
        }
        for r in report["samples"]
        if r["sample_id"] in ("N03", "N06", "N08", "N09")
    ]
    return public


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def markdown(report: Row) -> str:
    meta = report["meta"]
    agreement = report["agreement"]
    lines = [
        "# 新闻风险预警评测 v1",
        "",
        f"20 条新闻，{meta['positive_samples']} 条达到 MEDIUM+。标签口径为 {meta['label_mode']}。云端模型状态为 {meta['llm_status']}。",
        "单人草稿待复核，双人并集待仲裁。只有 adjudicated 表示导入仲裁表。模型与规则评测均未发出通知。",
        "",
        f"新闻池 SHA-256 为 \x60{meta['pool_sha256']}\x60。",
        "",
        "| 方法 | 原始报警 | 重复 | 合并后 | TP | FP | FN | TN | FPR | FNR | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["methods"].items():
        counts = [
            row[k]
            for k in ("raw_alert_count", "duplicate_alerts", "deduplicated_alerts")
        ]
        scores = [
            percent(row[k])
            for k in (
                "false_positive_rate",
                "false_negative_rate",
                "precision",
                "recall",
            )
        ]
        lines.append(
            "| "
            + " | ".join(map(str, [name, *counts, *row["matrix"].values(), *scores]))
            + " |"
        )
    lines += [
        "",
        f"跨股样本 {meta['cross_symbol_samples']} 条，按规范化 URL 或标题合并后保留 {meta['events']} 篇。关键词按查询股票计报警，机构新闻按一条计。混淆矩阵始终按原始 20 条计。",
        "",
    ]
    if cloud := report["methods"].get("llm_judge"):
        matrix = cloud["matrix"]
        baseline = report["methods"]["keyword_rule"]["matrix"]
        model = meta["models"]["llm_judge"]
        fp_delta = matrix["fp"] - baseline["fp"]
        fn_delta = matrix["fn"] - baseline["fn"]
        lines.extend(
            [
                f"云端 {model} 命中 {matrix['tp']} 条、误报 {matrix['fp']} 条。与按篇关键词相比，误报数变化为 {fp_delta:+d}，漏报数变化为 {fn_delta:+d}。",
                f"Cloud {model} recorded {matrix['tp']} true positives and {matrix['fp']} false positives. Changes from per-article keywords were {fp_delta:+d} false positives and {fn_delta:+d} false negatives.",
                "",
            ]
        )
    if local := report["methods"].get("local_llm"):
        matrix = local["matrix"]
        lines.extend(
            [
                f"本地 {meta['models']['local_llm']} 命中 {matrix['tp']} 条、误报 {matrix['fp']} 条。与按篇关键词相比，误报数变化为 {matrix['fp'] - report['methods']['keyword_rule']['matrix']['fp']:+d}，漏报数变化为 {matrix['fn'] - report['methods']['keyword_rule']['matrix']['fn']:+d}。",
                "N06 从三只股票的订阅合为一篇。N08 的法律风险未命中关键词。N03 的 SEC 通报没有给出涉事机构与持仓的明确联系，本地模型却推断出科技股敞口。N09 拒签表态仍需要核查法案生效条件。模型理由未经事实核验。",
                "",
            ]
        )
    if agreement:
        lines.append(
            f"四级完全一致率 {percent(agreement['exact_agreement'])}，预警一致率 {percent(agreement['binary_agreement'])}，二分类 Cohen κ 为 {agreement['cohen_kappa']}。分歧见 JSON 中的 agreement.disagreements。"
        )
    else:
        lines.append("未收到 B 表，双人一致率及 κ 均待计算。")
    lines += [
        "",
        "## 耗时与观察窗口",
        "",
        "分位数使用最近秩法。回看采集的发布至抓取间隔包含积压旧闻，无法据此推算常态在线响应。watch 等待 900 秒，Actions 每小时第 0、25、50 分钟触发。",
        "",
    ]
    for key, s in [
        ("发布至抓取（秒）", report["live_discovery_latency"]["stats"]),
        *[(f"{k} 判定（ms）", v) for k, v in report["analyzer_processing_ms"].items()],
        ("飞书投递（ms）", report["push_delivery_ms"]),
    ]:
        lines.append(
            f"- {key} "
            + (
                f"n={s['n']}，p50 {s['p50']}，p95 {s['p95']}，范围 {s['min']} 至 {s['max']}"
                if s
                else "无实测数据"
            )
        )
    lines += [
        "",
        "## 逐条核查",
        "",
        "| 编号 | 参考等级 | " + " | ".join(report["methods"]) + " |",
        "|---|---|" + "---|" * len(report["methods"]),
    ]
    for r in report["samples"]:
        lines.append(
            "| "
            + " | ".join([r["sample_id"], r["gold_risk_level"], *r["levels"].values()])
            + " |"
        )
    lines += [
        "",
        "模型版本与评测口径见 [机器可读报告](news_eval_report.json) 和 [标注指南](ANNOTATION_GUIDE.md)。历史窗口独立计分，见 [冻结报告](../risk_blind/REPORT_v1.md)。",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--labels", type=Path)
    source.add_argument("--labels-c", type=Path)
    parser.add_argument("--labels-b", type=Path)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--push-log", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--run-llm", action="store_true")
    mode.add_argument("--local-gguf", type=Path)
    args = parser.parse_args()
    original = read(HERE / "news_pool_20.json")
    pool = normalize(original)
    items = pool["samples"]
    if pool != original or blind_sheet(pool) != read(HERE / "blind_sheet_20.json"):
        raise ValueError("Pool or blank sheet changed")
    dump(pool)
    ref, agreement_stats, label_mode = references(args, items)
    groups = group_articles(items)
    caches = {
        "llm_judge": cached(pool, groups, args.run_llm),
        "local_llm": cached(pool, groups, path=LOCAL_CACHE, weights=args.local_gguf),
    }
    measured = (
        [r["keyword_ms"] for r in read(REPORT)["samples"]]
        if args.verify and REPORT.exists()
        else None
    )
    report = evaluate(
        pool,
        ref,
        agreement_stats,
        label_mode,
        caches,
        deliveries(args.push_log, items),
        measured,
    )
    public = dump(public_view(report))
    outputs = {
        REPORT: dump(report),
        HERE / "REPORT_NEWS_v1.md": markdown(report),
        PUBLIC: public,
        SEED: public,
    }
    if label_mode != "single_draft":
        outputs[HERE / "gold_20.json"] = dump(
            {"pool_sha256": pool["sha256"], "mode": label_mode, "samples": ref}
        )
    for path, text in outputs.items():
        audit(text)
        if args.verify and (
            not path.exists() or path.read_text(encoding="utf8") != text
        ):
            raise ValueError(f"Offline verification failed for {path.name}")
    if not args.verify:
        for path, text in outputs.items():
            path.write_text(text, encoding="utf8")
    print(
        "Verified" if args.verify else "Exported",
        label_mode,
        report["meta"]["llm_status"],
        report["methods"],
    )


if __name__ == "__main__":
    main()
