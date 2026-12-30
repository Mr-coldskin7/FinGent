"""Send one explicitly marked Feishu drill, or verify the signed card locally."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv
import httpx
from config import ENV_FILE
from Sentinel.notifier import SHANGHAI, build_feishu_card, notify_alert
from Sentinel.schemas import AffectedHolding, HumanConfirmItem, RiskAlert

LINK = (
    os.getenv("FINGENT_MONITOR_URL", "").strip()
    or "https://mr-coldskin7.github.io/FinGent/#/monitor"
)


def drill() -> RiskAlert:
    return RiskAlert(
        alert_id="alt_demo_TSM",
        event_id="evt_demo_filing",
        symbol="TSM",
        title="风险预警 · 模拟演练｜供应商公告影响两只样例组合",
        risk_level="HIGH",
        created_at=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        impact_analysis="模拟台积电调整产能指引，风险可能沿代工供应链传导至英伟达。仅用于验证群机器人。",
        affected_holdings=[
            AffectedHolding(
                portfolio_id="pf_semi_supply",
                portfolio_name="半导体产业链组合（样例）",
                symbol="TSM",
                weight=0.13,
                relation="direct",
                transmission_path=["TSM", "pf_semi_supply"],
            ),
            AffectedHolding(
                portfolio_id="pf_tech_growth",
                portfolio_name="北美科技成长组合（样例）",
                symbol="NVDA",
                weight=0.14,
                relation="indirect",
                transmission_path=["TSM", "NVDA", "pf_tech_growth"],
            ),
        ],
        action_recommendations=["核实公告与持仓敞口，本次演练无需交易。"],
        human_confirm_items=[
            HumanConfirmItem(id="hc_1", text="核对公告原文和生效时间"),
            HumanConfirmItem(
                id="hc_2",
                reason_type="low_confidence",
                text="复核 TSM → NVDA 的传导路径",
            ),
        ],
    )


def with_link(payload: dict) -> dict:
    payload["card"]["elements"].append(
        {"tag": "markdown", "content": f"[查看实时监控]({LINK})"}
    )
    return payload


def preview(alert: RiskAlert, secret: str) -> None:
    payload = with_link(build_feishu_card(alert, secret=secret))
    card = json.loads(json.dumps(payload))["card"]
    title = card["header"]["title"]["content"]
    message = card["elements"][0]["content"]
    key = f"{payload['timestamp']}\n{secret}".encode()
    expected = base64.b64encode(hmac.digest(key, b"", hashlib.sha256)).decode()
    if not (
        payload["msg_type"] == "interactive"
        and card["header"]["template"] == "red"
        and "风险预警" in title
        and message.count("- [ ]") == 2
        and LINK in card["elements"][-1]["content"]
        and hmac.compare_digest(expected, payload["sign"])
    ):
        raise ValueError("card or signature")
    print("status=dry_run channel=feishu signature=verified")
    print(title, message, LINK, sep="\n")


async def send_card(url: str, payload: dict) -> tuple[bool, str | None]:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(url, json=with_link(payload))
        if response.status_code != 200:
            return False, f"HTTP {response.status_code}"
        result = response.json()
        code = result.get("code", result.get("StatusCode"))
        if code == 0:
            return True, None
        return False, f"Feishu code {code}" if type(
            code
        ) is int else "Invalid acknowledgement"
    except (httpx.HTTPError, ValueError, AttributeError):
        return False, "Connection or response error"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_dotenv(ENV_FILE, override=False)
    url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()
    if not args.dry_run and not url:
        print(
            "1. 在飞书群添加自定义机器人，设置关键词“风险预警”。\n2. 在项目根目录 .env 填入 FEISHU_WEBHOOK_URL，启用签名时再填 FEISHU_WEBHOOK_SECRET。\n3. 运行 uv run python scripts/test_feishu_push.py 并在手机上查收演练卡片。"
        )
        return 2
    alert = drill()
    start = time.monotonic()
    try:
        if args.dry_run:
            preview(alert, secret or "local-drill")
            return 0
        if not url.startswith("https://open.feishu.cn/open-apis/bot/v2/hook/"):
            raise ValueError("invalid webhook")
        log = asyncio.run(
            notify_alert(
                alert,
                feishu_url=url,
                wecom_url="",
                feishu_secret=secret,
                sender=send_card,
            )
        )[0]
        status, error, sent_at = log.status, log.error, log.sent_at
    except Exception:
        status, error, sent_at = (
            "failed",
            "Check card, webhook configuration or network",
            alert.created_at,
        )
    print(
        f"status={status} channel=feishu sent_at={sent_at} elapsed_ms={round((time.monotonic() - start) * 1000)} error={error or '-'}"
    )
    return 0 if status == "sent" else 1


if __name__ == "__main__":
    sys.exit(main())
