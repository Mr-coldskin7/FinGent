"""Render one saved consultation as a Markdown audit report. Pure formatting, no LLM."""

from __future__ import annotations

from typing import Any, Mapping

_STRONGER = {
    "bull": "“风险被高估”一方",
    "bear": "“风险被低估”一方",
    "even": "双方相当",
}


def _cell(v: Any) -> str:
    return str(v if v not in (None, "") else "-").replace("|", "\\|").replace("\n", " ")


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(map(_cell, r)) + " |" for r in rows),
        "",
    ]


def render_report(c: Mapping[str, Any]) -> str:
    a = c.get("risk_alert") or {}
    ev = c.get("event") or {}
    steps = c.get("transcript") or []
    out = [f"# {a.get('title') or '风险提示'}", ""]
    out += _table(
        ["项目", "内容"],
        [
            ["预警编号", a.get("alert_id")],
            ["事件编号", a.get("event_id")],
            ["标的", a.get("symbol") or "市场整体"],
            ["风险等级", f"{a.get('risk_level')}（{a.get('risk_score')} 分）"],
            ["置信度", f"{a.get('confidence') or 0:.0%}"],
            ["处理状态", a.get("status")],
            ["事件时间", ev.get("occurred_at")],
            ["会诊开始", steps[0]["at"] if steps else None],
            ["用时", f"{steps[-1]['t_ms'] / 1000:.0f} 秒" if steps else None],
            ["规则版本", a.get("rule_version")],
        ],
    )
    out += ["## 分级依据", "", *(f"- {d}" for d in a.get("risk_drivers") or []), ""]
    out += ["## 影响分析", "", str(a.get("impact_analysis") or "-"), ""]

    if a.get("causes"):
        out += ["## 归因", ""]
        out += _table(
            ["原因", "置信度", "证据", "核对结果"],
            [
                [
                    x["claim"],
                    f"{x['confidence']:.0%}",
                    "、".join(x["evidence"]),
                    "可核对" if x["supported"] else "未能核对",
                ]
                for x in a["causes"]
            ],
        )
    if panel := a.get("aml_panel"):
        out += [
            "## 可疑交易会诊",
            "",
            f"**{panel['recommendation']}**：{panel['summary']}",
            "",
        ]
        out += _table(
            ["角色", "意见", "理由与交易编号"],
            [
                [
                    o["agent_label"],
                    o["recommendation"] or f"未完成：{o['error']}",
                    "；".join(
                        f"{r['text']}（{'、'.join(r['tx_ids'])}）" for r in o["reasons"]
                    ),
                ]
                for o in panel["opinions"]
            ],
        )
    out += ["## 受影响持仓", ""]
    if a.get("affected_holdings"):
        out += _table(
            ["组合", "代码", "占比", "关联", "传导路径", "说明"],
            [
                [
                    h.get("portfolio_name") or h["portfolio_id"],
                    h["symbol"],
                    f"{h['weight']:.1%}",
                    "直接" if h["relation"] == "direct" else "间接",
                    " → ".join(h["transmission_path"]),
                    h["impact_note"],
                ]
                for h in a["affected_holdings"]
            ],
        )
    else:
        out += ["未发现受影响持仓。", ""]
    if a.get("stress_tests"):
        out += ["## 压力测试", ""]
        out += _table(
            ["组合", "情景", "组合影响", "影响最大的持仓", "未计入"],
            [
                [
                    s.get("portfolio_name") or s["portfolio_id"],
                    s["scenario"],
                    f"{s['portfolio_impact_pct']:.1%}" if s["impacts"] else "数据不足",
                    "、".join(
                        f"{i['symbol']} {i['impact_pct']:.1%}" for i in s["impacts"][:3]
                    ),
                    "、".join(s["not_counted"]),
                ]
                for s in a["stress_tests"]
            ],
        )
        out += ["按历史 beta 线性估算，用于衡量敞口，不是对走势的预测。", ""]
    if a.get("debate"):
        d = a["debate"]
        out += [
            "## 多空辩论",
            "",
            f"**风险被高估**：{d['bull']}",
            "",
            f"回应：{d['bull_reply']}",
            "",
            f"**风险被低估**：{d['bear']}",
            "",
            f"回应：{d['bear_reply']}",
            "",
            f"**裁判**：{_STRONGER[d['stronger']]}。{d['summary']}",
            "",
        ]
    out += ["## 建议动作", ""]
    out += [*(f"- {x}" for x in a.get("action_recommendations") or []), ""]
    out += ["## 需人工确认", ""]
    out += [
        f"- [{'x' if x['checked'] else ' '}] {x['text']}"
        for x in a.get("human_confirm_items") or []
    ] or ["无。"]
    out += ["", "## 投票与过程", ""]
    out += _table(
        ["时间", "角色", "投票", "置信度"],
        [
            [
                f"{s['t_ms'] / 1000:.1f}s",
                s.get("agent"),
                s.get("vote") or "未完成",
                f"{s['confidence']:.0%}" if s.get("confidence") is not None else None,
            ]
            for s in steps
            if s["kind"] in ("agent_report", "agent_error")
        ],
    )
    out += _table(
        ["时间", "角色", "工具", "耗时", "结果"],
        [
            [
                f"{s['t_ms'] / 1000:.1f}s",
                s.get("agent"),
                s.get("tool"),
                f"{s.get('duration_ms', 0)} ms",
                str(s.get("error") or s.get("output") or "")[:80],
            ]
            for s in steps
            if s["kind"] in ("tool_end", "tool_error")
        ],
    )
    out += ["## 证据来源", ""]
    out += [
        f"- {e['id']}：{e.get('title') or e.get('source_type')} {e.get('url') or ''}".rstrip()
        for e in a.get("evidence") or []
    ] or ["无。"]
    out += ["", "本报告由系统自动生成，仅供风险监察参考，不构成投资建议。", ""]
    return "\n".join(out)
