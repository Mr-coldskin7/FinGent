"""飞书 / 企业微信 / 邮箱 / 微信 iLink 主动推送模块（仅自动推送 HIGH / MEDIUM 风险，带去重与脱敏）。

安全约束：
- Webhook URL 与签名密钥仅从环境变量读取，绝不写入数据库、日志或错误文本；
- 同一 push_id 已成功推送时自动跳过，避免重复打扰；
- 卡片/消息标题默认包含「风险预警」关键词，兼容飞书/企微关键词安全校验。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from zoneinfo import ZoneInfo

import httpx

from Sentinel.email_push import mailbox, send_email
from Sentinel.ilink_bridge import ilink_paths, push_ilink
from Sentinel.schemas import PushChannel, PushLog, RiskAlert
from Sentinel.store import SentinelStore

SHANGHAI = ZoneInfo("Asia/Shanghai")
PUSHABLE_LEVELS = frozenset({"HIGH", "MEDIUM"})

WebhookSender = Callable[[str, dict[str, Any]], Awaitable[tuple[bool, Optional[str]]]]

_WEBHOOK_URL_RE = re.compile(
    r"https?://(?:open\.(?:feishu\.cn|larksuite\.com)/open-apis/bot/v2/hook/[^\s\"']+|"
    r"qyapi\.weixin\.qq\.com/cgi-bin/webhook/send\?key=[^\s\"']+)",
    re.IGNORECASE,
)


def sanitize_error(msg: str | None) -> str | None:
    """移除错误文本中可能携带的 Webhook 地址，防止泄露密钥。"""
    if not msg:
        return None
    return _WEBHOOK_URL_RE.sub("<REDACTED_WEBHOOK_URL>", msg)[:240]


def _feishu_sign(secret: str, timestamp: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def _preview_lines(alert: RiskAlert) -> list[str]:
    direct = [
        f"{h.portfolio_name}({h.symbol} {h.weight * 100:.0f}%)"
        for h in alert.affected_holdings
        if h.relation == "direct"
    ]
    indirect = [
        f"{h.portfolio_name}({h.symbol})"
        for h in alert.affected_holdings
        if h.relation == "indirect"
    ]
    lines: list[str] = []
    if direct:
        lines.append("直接持仓组合：" + "、".join(direct[:4]))
    if indirect:
        lines.append("间接传导组合：" + "、".join(indirect[:4]))
    if alert.action_recommendations:
        lines.append("首要建议：" + alert.action_recommendations[0])
    if alert.human_confirm_items:
        lines.append(
            f"待人工确认：{len(alert.human_confirm_items)} 项（请进入指挥中心复核）"
        )
    return lines


def _card_title(alert: RiskAlert) -> str:
    sym = alert.symbol or "宏观事件"
    base = alert.title or f"{sym} 异常风险触发"
    if "风险预警" in base:
        return f"【{alert.risk_level}】{base}"
    return f"【{alert.risk_level} 风险预警】{sym} — {base}"


def build_feishu_card(alert: RiskAlert, *, secret: str | None = None) -> dict[str, Any]:
    """构造飞书自定义机器人 Interactive 卡片消息体。"""
    template = "red" if alert.risk_level == "HIGH" else "orange"
    lines = _preview_lines(alert)
    confirm_md = (
        "\n".join(f"- [ ] {item.text}" for item in alert.human_confirm_items)
        or "- 暂无额外人工确认项"
    )
    actions_md = (
        "\n".join(
            f"{i + 1}. {act}" for i, act in enumerate(alert.action_recommendations)
        )
        or "1. 请关注后续行情与公告进展"
    )
    body_md = (
        f"**风险等级**：`{alert.risk_level}`  |  **标的**：`{alert.symbol or '宏观'}`\n"
        f"**影响摘要**：{alert.impact_analysis or '请查看详情'}\n\n"
        + ("\n".join(f"- {ln}" for ln in lines) + "\n\n" if lines else "")
        + f"**建议处置动作**：\n{actions_md}\n\n"
        + f"**待人工确认事项**：\n{confirm_md}"
    )
    payload: dict[str, Any] = {
        "msg_type": "interactive",
        "card": {
            "header": {
                "template": template,
                "title": {"tag": "plain_text", "content": _card_title(alert)},
            },
            "elements": [
                {"tag": "markdown", "content": body_md},
                {
                    "tag": "note",
                    "elements": [
                        {
                            "tag": "plain_text",
                            "content": f"预警编号：{alert.alert_id} ｜ 事件编号：{alert.event_id}",
                        }
                    ],
                },
            ],
        },
    }
    if secret:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = _feishu_sign(secret, ts)
    return payload


def build_wecom_markdown(alert: RiskAlert) -> dict[str, Any]:
    """构造企业微信群机器人 Markdown 消息体。"""
    color = "warning" if alert.risk_level == "HIGH" else "info"
    lines = _preview_lines(alert)
    confirm_md = (
        "\n".join(f"> - {item.text}" for item in alert.human_confirm_items)
        or "> - 暂无"
    )
    content = (
        f'### <font color="{color}">{_card_title(alert)}</font>\n'
        f"**标的**：{alert.symbol or '宏观事件'}  **预警编号**：`{alert.alert_id}`\n"
        f"**影响分析**：{alert.impact_analysis or '详见指挥中心'}\n"
        + ("\n".join(f"> {ln}" for ln in lines) + "\n" if lines else "")
        + f"**待人工确认事项**：\n{confirm_md}"
    )
    return {"msgtype": "markdown", "markdown": {"content": content}}


def build_email_text(alert: RiskAlert) -> str:
    parts = [
        f"标的：{alert.symbol or '宏观事件'}",
        f"影响分析：{alert.impact_analysis or '详见指挥中心'}",
        *_preview_lines(alert),
    ]
    if alert.action_recommendations:
        parts += ["", "建议处置动作："]
        parts += [f"{i}. {a}" for i, a in enumerate(alert.action_recommendations, 1)]
    if alert.human_confirm_items:
        parts += ["", "待人工确认事项："]
        parts += [f"- {item.text}" for item in alert.human_confirm_items]
    return "\n".join([*parts, "", f"预警编号：{alert.alert_id}"])


async def _default_http_sender(
    url: str, payload: dict[str, Any]
) -> tuple[bool, str | None]:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload)
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code}"
        try:
            body = resp.json()
        except Exception:
            return True, None
        # 飞书成功 code=0 或 StatusCode=0；企微成功 errcode=0
        errcode = body.get("errcode", body.get("code", body.get("StatusCode", 0)))
        if errcode not in (0, None):
            errmsg = body.get("errmsg") or body.get("msg") or f"code={errcode}"
            return False, str(errmsg)
        return True, None
    except Exception as exc:
        return False, sanitize_error(f"{type(exc).__name__}: {exc}")


def _push_id(alert_id: str, channel: str) -> str:
    return f"push_{alert_id}_{channel}"


async def notify_alert(
    alert: RiskAlert,
    store: SentinelStore | None = None,
    *,
    feishu_url: str | None = None,
    wecom_url: str | None = None,
    feishu_secret: str | None = None,
    ilink_bridge_path: str | Path | None = None,
    ilink_data_dir: str | Path | None = None,
    dry_run: bool = False,
    preview_all: bool = False,
    sender: WebhookSender | None = None,
    now_iso: str | None = None,
) -> list[PushLog]:
    """对单条预警执行自动推送（仅 HIGH / MEDIUM），写入推送记录。"""
    if alert.status != "pending" or alert.risk_level not in PUSHABLE_LEVELS:
        return []

    resolved_feishu = (
        feishu_url
        if feishu_url is not None
        else os.environ.get("FEISHU_WEBHOOK_URL", "").strip()
    )
    resolved_wecom = (
        wecom_url
        if wecom_url is not None
        else os.environ.get("WECOM_WEBHOOK_URL", "").strip()
    )
    resolved_secret = (
        feishu_secret
        if feishu_secret is not None
        else os.environ.get("FEISHU_WEBHOOK_SECRET", "").strip()
    )

    send = sender or _default_http_sender
    title = _card_title(alert)
    preview = _preview_lines(alert)

    targets: list[tuple[PushChannel, str, dict[str, Any]]] = []
    if resolved_feishu:
        targets.append(
            (
                "feishu",
                resolved_feishu,
                build_feishu_card(alert, secret=resolved_secret or None),
            )
        )
    if resolved_wecom:
        targets.append(("wecom", resolved_wecom, build_wecom_markdown(alert)))

    script, data_dir = ilink_paths(ilink_bridge_path, ilink_data_dir)
    box = mailbox()
    # A routine simulation has its own channel. Settings previews preserve each channel.
    simulated = dry_run and not preview_all and bool(targets or box)
    if simulated:
        targets, box = [], None
    if not targets and box is None and (script is None or simulated):
        targets.append(("dry_run", "", {}))
        dry_run = True

    logs: list[PushLog] = []
    skip_statuses = ("sent", "dry_run") if dry_run else ("sent",)
    completed = {
        log.push_id
        for log in (store.list_push_logs(alert.alert_id) if store else [])
        if log.status in skip_statuses
    }

    def delivery_key(channel: str) -> str:
        # Preserve the iLink suffix for the settings page and legacy replay IDs.
        key = _push_id(alert.alert_id, channel)
        return f"preview_{key}" if dry_run and channel != "dry_run" else key

    def record(channel: PushChannel, push_id: str, ok: bool, error: str | None) -> None:
        log = PushLog(
            push_id=push_id,
            alert_id=alert.alert_id,
            channel=channel,
            risk_level=alert.risk_level,
            sent_at=now_iso or datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            status="dry_run" if dry_run else ("sent" if ok else "failed"),
            title=title,
            preview_lines=preview,
            error=sanitize_error(error),
        )
        if store is not None:
            store.record_push_log(log)
        logs.append(log)

    for channel, url, payload in targets:
        key = delivery_key(channel)
        if key not in completed:
            ok, err = (True, None) if dry_run else await send(url, payload)
            record(channel, key, ok, err)

    if box is not None:
        key = delivery_key("email")
        if key not in completed:
            ok, err = (
                (True, None)
                if dry_run
                else await send_email(box, title, build_email_text(alert))
            )
            record("email", key, ok, err)

    if script is not None:
        key = delivery_key("wecom_ilink" if resolved_wecom else "wecom")
        if key not in completed:
            ok, err = (
                (True, None)
                if dry_run
                else await push_ilink(script, data_dir, alert, key)
            )
            record("wecom", key, ok, err)
    return logs
