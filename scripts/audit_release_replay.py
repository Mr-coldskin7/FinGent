"""Offline privacy and contract gate for public replay JSON. See docs/GRAPH_AND_EVAL.md."""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pydantic import ValidationError
from Sentinel.export_replay import (
    KEY_PREFIX,
    audit_replay_payload,
    build_acts,
    build_timeline,
)
from Sentinel.portfolios import load_portfolios, load_relations
from Sentinel.schemas import EvaluationReport, ReplayBundle

REPORT = ROOT / "Eval/risk_blind/evaluation_report.json"
GRAPH = ROOT / "config/relations.yaml"
Row = dict[str, Any]
KEY = r"(?:[a-z0-9_-]*api[_-]?key|[a-z0-9_-]*secret|[a-z0-9_-]*token|password|private_key)"
PRIVATE_FIELD = re.compile(
    rf"{KEY}|(?:client|customer|account|real|full|user|owner)_?name|account_?(?:id|number)|客户姓名|真实姓名|身份证号",
    re.I,
)
PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "secret assignment": re.compile(
        rf"""\b{KEY}['"]?\s*[:=]\s*['"]?[^\s'"\x7d,]""", re.I
    ),
    "credential": re.compile(rf"\b(?:{KEY_PREFIX}[\w-]{{8,}}|bearer\s+\S+)", re.I),
    "webhook": re.compile(
        r"hooks\.slack\.com/(?:services|workflows)/|discord(?:app)?\.com/api/(?:v\d+/)?webhooks/"
        r"|(?:oapi|api)\.dingtalk\.com/robot/send|open\.feishu\.cn/open-apis/bot/"
        r"|qyapi\.weixin\.qq\.com/cgi-bin/webhook/",
        re.I,
    ),
    "private host": re.compile(
        r"(?<![a-z0-9-])(?:localhost|host\.docker\.internal)\b"
        r"|(?<![\d.])(?:0\.0\.0\.0|(?:127|10)(?:\.\d{1,3}){3}|"
        r"(?:192\.168|169\.254|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2})(?![\d.])",
        re.I,
    ),
    "long secret": re.compile(r"[0-9a-fA-F]{32,}|[A-Za-z0-9+]{32,}={0,2}"),
}
DOMAIN_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
ISO_TIME = re.compile(
    r"\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)"
)


class Violation(ValueError):
    """Only static rule names go into diagnostics. Never echo the suspect input."""


def require(ok: Any, rule: str) -> None:
    if not ok:
        raise Violation(rule)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read(path: Path) -> Row:
    obj = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    require(isinstance(obj, dict), "JSON object required")
    return obj


def url_check(value: Any):
    if value in (None, ""):
        return
    require(
        isinstance(value, str) and value.startswith("https://"), "url HTTPS required"
    )
    require(
        not re.search(r"[\s\\\x00-\x1f\x7f…]|\.\.\.", unquote(value)), "invalid url"
    )
    url = urlsplit(value)
    host = url.hostname
    require(host and url.username is None and not url.netloc.endswith(":"), "url host")
    require(url.port is None or url.port > 0, "url port")
    assert host is not None
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        domain = host.encode("idna").decode("ascii")
        labels = domain.split(".")
        require(
            len(domain) <= 253
            and len(labels) >= 2
            and all(DOMAIN_LABEL.fullmatch(label) for label in labels)
            and re.fullmatch(r"[a-z]{2,}|xn--[a-z0-9-]+", labels[-1]),
            "invalid url domain",
        )
        require(
            labels[-1] not in {"local", "internal", "localhost", "lan", "home"},
            "private host",
        )
    else:
        require(addr.is_global and not addr.is_multicast, "private host")


def scan_text(text: str):
    decoded = unquote(text)
    basic = audit_replay_payload(decoded)
    if basic:
        raise Violation(basic[0])
    for label, pattern in PATTERNS.items():
        require(not pattern.search(decoded), label)
    # Slash is both a Base64 character and a path separator. Exclude ordinary URL paths.
    free_text = re.sub(r"https?://\S+", "", decoded)
    require(not re.search(r"[A-Za-z0-9+/]{32,}={0,2}", free_text), "long Base64 secret")


def scan(value: Any, public: dict):
    if isinstance(value, dict):
        for key, v in value.items():
            scan_text(key)
            require(
                not (PRIVATE_FIELD.fullmatch(key) and v not in (None, "")),
                "secret or personal field",
            )
            if key == "portfolio_id":
                require(v in public, "portfolio_id outside sample allowlist")
            scan(v, public)
            if key.lower().endswith(("url", "_uri")):
                url_check(v)
    elif isinstance(value, list):
        for v in value:
            scan(v, public)
    elif isinstance(value, str):
        scan_text(value)
    elif isinstance(value, (float, int)):
        require(math.isfinite(value), "non-finite number")
        scan_text(str(value))


def strings(items: Any) -> bool:
    return isinstance(items, list) and all(
        isinstance(s, str) and s.strip() for s in items
    )


def stamp(value: str, field: str) -> datetime:
    require(isinstance(value, str) and ISO_TIME.fullmatch(value), field + " timestamp")
    return datetime.fromisoformat(value)


def published(value: str) -> datetime:
    # contract.ts accepts a filing date alone. Date.parse treats it as midnight UTC.
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        value += "T00:00:00Z"
    return stamp(value, "published_at")


def index(rows: list, field: str) -> dict:
    result = {r[field]: r for r in rows}
    require(
        len(result) == len(rows) and strings(list(result)),
        "duplicate or empty " + field,
    )
    return result


def count(rate: float, total: int, field: str) -> int:
    require(type(rate) in (int, float) and 0 <= rate <= 1, field)
    n = math.floor(rate * total + 0.5)
    require(
        abs((n / total if total else 0) - rate) <= 0.0051,
        field + " inconsistent with count",
    )
    return n


def project_score(score: Row) -> Row:
    """The lossless checks run on the bundle. Compact replays retain the frontend projection."""
    report = EvaluationReport.model_validate(score, strict=True)
    pos, neg = report.positive_samples, report.negative_samples
    require(
        pos >= 0 and neg >= 0 and 0 < pos + neg == report.sample_size <= 2**53 - 1,
        "evaluation.sample_size",
    )
    metrics = score["metrics"]
    fp = count(metrics["false_positive_rate"], neg, "false_positive_rate")
    fn = count(metrics["false_negative_rate"], pos, "false_negative_rate")
    for rate in (
        report.metrics.precision,
        report.metrics.recall,
        report.metrics.citation_valid_rate,
    ):
        require(rate is None or 0 <= rate <= 1, "evaluation.metrics")
    return dict(
        tp=pos - fn,
        fp=fp,
        fn=fn,
        tn=neg - fp,
        errors=[
            dict(
                kind="FN" if c.type == "false_negative" else "FP",
                id=" ".join(filter(None, [c.symbol, c.date])) or c.case_id,
                reason="。原因：".join(filter(None, [c.what_happened, c.root_cause]))
                or "未说明",
            )
            for c in report.error_cases
        ],
        candidate="；".join(
            c.candidate_rule for c in report.error_cases if c.candidate_rule
        ),
    )


def check_score(score: Row | None, compact: bool, strict: bool):
    if score is None:
        require(not strict, "strict-eval requires evaluation")
        return
    if compact:
        require(
            all(
                type(score[k]) is int and 0 <= score[k] < 2**53
                for k in ("tp", "fp", "fn", "tn")
            )
            and isinstance(score["candidate"], str)
            and isinstance(score["errors"], list),
            "evaluation",
        )
        for e in score["errors"]:
            require(
                strings([e["id"], e["reason"]]) and e["kind"] in ("FP", "FN"),
                "evaluation.errors",
            )
    else:
        project_score(score)
    if strict:
        reference = read(REPORT)
        expected = project_score(reference) if compact else reference
        require(score == expected, "strict-eval mismatch")


def check_holdings(data: Row, public: dict, compact: bool):
    require(isinstance(data.get("portfolios", []), list), "portfolios")
    groups = index(data.get("portfolios", []), "portfolio_id")
    require(compact or groups, "portfolios")
    allowed = groups if "portfolios" in data else public
    weights = {
        pid: {h.symbol: h.weight for h in p.holdings} for pid, p in public.items()
    }

    def check_weight(pid, h):
        symbol = h["symbol"]
        require(pid in allowed and symbol in weights[pid], "unknown sample holding")
        require(
            "weight" not in h or h["weight"] == weights[pid][symbol],
            "non-sample holding weight",
        )

    for pid, p in groups.items():
        require(
            "样例" in p.get("category", "") or "样例" in p["name"],
            "portfolio sample marker 样例",
        )
        require(
            "aum_usd" not in p or p["aum_usd"] == public[pid].aum_usd,
            "non-sample aum_usd",
        )
        for h in p.get("holdings", []):
            check_weight(pid, h)
    seen = set()
    for a in data["alerts"]:
        require(isinstance(a["affected_holdings"], list), "affected_holdings")
        for h in a["affected_holdings"]:
            pid = h["portfolio_id"]
            check_weight(pid, h)
            seen.add(pid)
            if compact:
                require(h["kind"] in ("direct", "indirect"), "affected_holdings.kind")
            else:
                require(strings(h.get("transmission_path", [])), "transmission_path")
    if compact:
        n = data["total_portfolios"]
        require(type(n) is int and n > 0 and n >= len(seen), "total_portfolios")


def known(ids: list, at: datetime, events: dict, sources: dict):
    require(strings(ids), "evidence references")
    for ref in ids:
        if ref in sources:
            require(
                not sources[ref] or published(sources[ref]) <= at,
                "published_at after citation",
            )
        else:
            require(
                ref in events and events[ref] <= at, "unknown or future evidence_id"
            )


def check_graph(data: Row, graph: Path):
    supplied = index(data.get("relations", []), "edge_id")
    if not supplied:
        return
    reference = {r.edge_id: r.model_dump() for r in load_relations(graph.resolve())}
    for key, edge in supplied.items():
        require(
            key in reference
            and strings([edge.get("source_url"), edge.get("evidence_source")])
            and all(
                edge.get(k) == reference[key][k]
                for k in (
                    "source_id",
                    "target_id",
                    "relation_type",
                    "source_url",
                    "evidence_source",
                )
            ),
            "relation source differs from approved graph",
        )


def check_event_evidence(alert: Row, event: Row):
    # Risk.assess truncates EVENT excerpts to 500 characters. The rule fallback uses E01.
    fallback = any(v["agent"] == "sentinel-rule" for v in alert.get("agent_votes", []))
    for item in alert["evidence"]:
        if item["id"] == "EVENT" or (fallback and item["id"] == "E01"):
            summary = event.get("summary") or event.get("text", "")
            expected = summary[:500] if item["id"] == "EVENT" else summary
            require(
                item.get("url", "") == event.get("source_url", "")
                and item.get("excerpt", "") == expected,
                "event evidence URL or excerpt mismatch",
            )


def check_contract(data: Row, public: dict):
    require(data["schema_version"] == "1.0", "schema_version")
    meta = data["meta"]
    require(meta.get("is_historical_replay") is True, "is_historical_replay")
    disclaimer = meta.get("disclaimer")
    require(
        isinstance(disclaimer, str)
        and "不构成" in disclaimer
        and "投资建议" in disclaimer,
        "disclaimer",
    )
    require(strings([meta["story_title"]]), "story_title")
    bundle = ReplayBundle.model_validate(data, strict=True)
    check_holdings(data, public, False)
    source_events = index(data["events"], "event_id")
    events = {}
    for key, e in source_events.items():
        detected = stamp(e["detected_at"], "detected_at")
        require(
            stamp(e["occurred_at"], "occurred_at") <= detected,
            "occurred_at after detected_at",
        )
        require(
            strings(
                [
                    e.get("title") or e.get("summary") or key,
                    e.get("source_name") or "来源见链接",
                    e.get("symbol") or "宏观",
                ]
            ),
            "event text",
        )
        events[key] = detected
    alerts = {}
    for key, a in index(data["alerts"], "alert_id").items():
        at = stamp(a["created_at"], "created_at")
        require(
            a["event_id"] in events and events[a["event_id"]] <= at,
            "event_id or detected_at after created_at",
        )
        require(
            strings([a["title"], a["impact_analysis"]])
            and strings(a["action_recommendations"])
            and strings([i["text"] for i in a["human_confirm_items"]]),
            "alert text",
        )
        require(a["status"] in ("pending", "confirmed", "ignored"), "alert status")
        sources = {
            k: v.get("published_at") for k, v in index(a["evidence"], "id").items()
        }
        known(list(sources), at, events, sources)
        check_event_evidence(a, source_events[a["event_id"]])
        vote_at = None
        for step in a.get("consultation_steps", []):
            ts = stamp(step["timestamp"], "consultation timestamp")
            if step["step_type"] == "vote_summary" and vote_at is None:
                vote_at = ts
            require(
                strings(
                    [
                        step.get("agent_label") or step["agent"],
                        step["title"],
                        step.get("detail") or step["title"],
                    ]
                ),
                "consultation text",
            )
            known(step.get("evidence_ids", []), ts, events, sources)
        for vote in a.get("agent_votes", []):
            require(
                strings(
                    [
                        vote.get("agent_label") or vote["agent"],
                        vote.get("summary") or "未提供理由",
                    ]
                ),
                "vote text",
            )
            known(vote.get("evidence_ids", []), vote_at or at, events, sources)
        alerts[key] = at
    for p in bundle.push_logs:
        require(
            p.alert_id in alerts and stamp(p.sent_at, "sent_at") >= alerts[p.alert_id],
            "push alert_id or sent_at before created_at",
        )
        require(
            p.title.strip() or any(x.strip() for x in p.preview_lines), "push message"
        )
    return bundle


def check_compact(data: Row, public: dict):
    require(
        type(data["version"]) is int
        and data["version"] == 1
        and data["mode"] == "historical",
        "version / mode",
    )
    require(strings([data["title"], data["run_id"]]), "title / run_id")
    require(
        data["github_url"] != "" and data["video_url"] != "", "github_url / video_url"
    )
    check_holdings(data, public, True)
    for group in ("events", "alerts", "steps", "pushes"):
        field = "detected_at" if group == "events" else "at"
        require(isinstance(data[group], list), group)
        times = [stamp(r[field], group) for r in data[group]]
        require(times == sorted(times), group + " order")
    events = {}
    for key, e in index(data["events"], "id").items():
        detected = stamp(e["detected_at"], "detected_at")
        require(
            stamp(e["occurred_at"], "occurred_at") <= detected,
            "occurred_at after detected_at",
        )
        require(
            strings([e["type"], e["title"], e["symbol"], e["source"]])
            and e["source_url"] != ""
            and isinstance(e["raw_data"], dict),
            "event",
        )
        events[key] = detected
    sources = {}
    require(
        isinstance(data.get("sources", []), list)
        and isinstance(data.get("paths", []), list),
        "sources / paths",
    )
    for key, s in index(data.get("sources", []), "id").items():
        require(
            key not in events and strings([s["title"]]) and s["source_url"] != "",
            "sources",
        )
        sources[key] = s.get("occurred_at")
    alerts = {}
    for key, a in index(data["alerts"], "id").items():
        at = stamp(a["at"], "alerts.at")
        require(
            a["event_id"] in events and events[a["event_id"]] <= at,
            "event_id or detected_at after alert",
        )
        require(
            strings([a["title"], a["impact_analysis"]])
            and strings(a["action_recommendations"])
            and strings(a["human_confirm_items"])
            and a["risk_level"] in ("HIGH", "MEDIUM", "LOW")
            and a["status"] in ("PENDING", "CONFIRMED", "IGNORED"),
            "alert",
        )
        known(a["evidence"], at, events, sources)
        alerts[key] = at
    for s in data["steps"]:
        require(
            s["alert_id"] in alerts
            and strings([s["agent"], s["tool"], s["opinion"]])
            and isinstance(s["vote"], str),
            "steps",
        )
        known(s["evidence"], stamp(s["at"], "steps.at"), events, sources)
    for p in data["pushes"]:
        require(
            strings([p["channel"], p["recipient"], p["message"]])
            and p["alert_id"] in alerts
            and stamp(p["at"], "pushes.at") >= alerts[p["alert_id"]],
            "pushes.at or alert_id",
        )
    for path in data.get("paths", []):
        require(
            path["alert_id"] in alerts
            and strings(path["nodes"])
            and len(path["nodes"]) >= 2,
            "paths",
        )
        known(path["evidence"], alerts[path["alert_id"]], events, sources)


def audit(data: Row, strict_eval: bool = False, graph: Path = GRAPH):
    public = {p.portfolio_id: p for p in load_portfolios()}
    scan(data, public)
    check_graph(data, graph)
    require(data["events"] and data["alerts"], "events / alerts")
    if "schema_version" in data:
        bundle = check_contract(data, public)
        check_score(data.get("evaluation"), False, strict_eval)
        return bundle
    check_compact(data, public)
    check_score(data["evaluation"], True, strict_eval)
    return None


def add_path_sources(data: Row, edges: list[Row]):
    """Compact ReplayData already has paths. Attach the graph citations they traverse."""
    sources = data.setdefault("sources", [])
    taken = {s["id"] for s in sources + data["events"]}
    for edge in edges:
        left = {edge["source_id"], edge["source_label"]}
        right = {edge["target_id"], edge["target_label"]}
        ref = "graph:" + edge["edge_id"]
        for path in data.get("paths", []):
            nodes = path["nodes"]
            if any(
                (a in left and b in right) or (b in left and a in right)
                for a, b in zip(nodes, nodes[1:])
            ):
                source = dict(
                    id=ref,
                    type="关系图谱",
                    title=edge["relation_label"],
                    symbol="",
                    source="关系图谱",
                    source_url=edge["source_url"],
                    occurred_at="",
                    detected_at=data["events"][0]["detected_at"],
                    raw_data={"摘录": edge["evidence_source"]},
                )
                if ref not in taken:
                    sources.append(source)
                    taken.add(ref)
                else:
                    require(source in sources, "graph source ID conflict")
                if ref not in path["evidence"]:
                    path["evidence"].append(ref)


def assemble(data: Row, relations: Path, evaluation: Path, strict_eval: bool):
    # Keep raw fields (including model extensions), and reject unsafe inputs even if replaced.
    bundle = audit(data, graph=relations)
    score = read(evaluation)
    scan(score, {})
    check_score(score, False, strict_eval)
    edges = [edge.model_dump() for edge in load_relations(relations.resolve())]
    require(edges, "empty relations")
    data["relations"] = edges
    if bundle is None:
        data["evaluation"] = project_score(score)
        add_path_sources(data, edges)
    else:
        data["evaluation"] = score
        timeline = build_timeline(
            events=bundle.events,
            alerts=bundle.alerts,
            push_logs=bundle.push_logs,
            evaluation=EvaluationReport.model_validate(score),
        )
        data["timeline"] = [t.model_dump() for t in timeline]
        data["acts"] = [
            a.model_dump() for a in build_acts(timeline, bundle.meta.start_time)
        ]
    audit(data, strict_eval, relations)


def write_checked(output: Path, data: Row):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=output.parent,
        delete_on_close=False,
        mode="w",
        encoding="utf-8",
        newline="\n",
    ) as f:
        f.write(payload)
        f.close()
        Path(f.name).replace(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--assemble", type=Path, metavar="RAW")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--relations", type=Path, default=GRAPH)
    parser.add_argument("--evaluation", type=Path, default=REPORT)
    parser.add_argument(
        "--strict-eval", action="store_true", help="require the frozen v1 scorecard"
    )
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args(argv)
    if args.check and (not args.files or args.output):
        parser.error("--check requires files and takes no --output")
    if args.assemble and (args.files or not args.output):
        parser.error("--assemble requires one input and --output")
    failed = False
    for n, path in enumerate(args.files or [args.assemble], 1):
        try:
            data = read(path)
            if args.check:
                audit(data, args.strict_eval, args.relations)
            else:
                require(
                    args.output.resolve()
                    not in {
                        p.resolve()
                        for p in (path, args.evaluation, args.relations, GRAPH, REPORT)
                    },
                    "output conflicts with input",
                )
                assemble(data, args.relations, args.evaluation, args.strict_eval)
                write_checked(args.output, data)
        except Violation as exc:
            reason = str(exc)
        except ValidationError as exc:
            reason = "schema " + exc.errors(include_input=False)[0]["type"]
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            RecursionError,
        ) as exc:
            reason = "invalid input or output (" + type(exc).__name__ + ")"
        else:
            print(f"[{n}] PASS (0 violations)")
            continue
        failed = True
        print(f"[{n}] FAIL: {reason}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
