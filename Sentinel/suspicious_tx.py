"""银行反洗钱（AML）可疑交易监测演示模块（完全模拟数据，独立可接入）。

设计要点：
- 全量使用明显合成的香港银行模拟流水（SIM-HK-8801 ~ SIM-HK-8804），零真实客户信息，全部标记 is_simulated=True；
- 3 条确定性可疑交易检测规则：
  1. 拆分转账（structuring）：24 小时滚动窗口内同一账户 >= 3 笔单笔在 [threshold*0.5, threshold) 的转出，且累计 >= threshold；
  2. 快进快出（rapid_pass_through）：单笔转入 >= $20,000 后 120 分钟内向外部对手方累计转出 >= 85%；
  3. 深夜大额（late_night_large）：香港/北京时间（+08:00）00:00-05:00 单笔转出 >= $50,000，且达到该账户日间均值 3 倍（无日间历史时 >= $50,000）；
- 提供面向 1 号/2 号主干的事件适配钩子 `case_to_event_dict` / `detect_suspicious_events`，事件契约对齐团队约定；
- 提供轻量 SQLite 复核留痕存储 `AmlReviewStore`（支持 `FINGENT_AML_DB` 环境变量测试隔离）。
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AML_DB_PATH = PROJECT_ROOT / "memory" / "aml_demo.db"
HK_TZ = timezone(timedelta(hours=8))

TxDirection = Literal["in", "out"]
TxChannel = Literal["FPS", "SWIFT", "WIRE", "CHATS"]
AmlRuleCode = Literal["structuring", "rapid_pass_through", "late_night_large"]
AmlRiskLevel = Literal["HIGH", "MEDIUM"]
AmlReviewStatus = Literal["pending", "confirmed_suspicious", "escalated", "dismissed"]
AmlReviewAction = Literal["confirmed_suspicious", "escalated", "dismissed"]

AML_SOURCE_NAME = "银行反洗钱规则引擎（模拟数据）"
AML_DISCLAIMER = (
    "以下全部为模拟账户交易流水，仅用于银行反洗钱（AML）可疑交易监测与人工复核流程演示，"
    "不含任何真实客户信息。"
)

RULE_LABELS: dict[AmlRuleCode, str] = {
    "structuring": "拆分转账",
    "rapid_pass_through": "快进快出",
    "late_night_large": "深夜大额",
}


def _now_iso() -> str:
    return datetime.now(HK_TZ).isoformat(timespec="seconds")


def _parse_hk_datetime(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=HK_TZ)
    return dt.astimezone(HK_TZ)


def _format_hk_iso(dt: datetime) -> str:
    return dt.astimezone(HK_TZ).isoformat(timespec="seconds")


def _is_late_night(dt_hk: datetime, start_hour: int, end_hour: int) -> bool:
    hour = dt_hk.hour
    if start_hour < end_hour:
        return start_hour <= hour < end_hour
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return False


# ───────────────────────── 1. Pydantic v2 数据模型 ─────────────────────────


class BankTransaction(BaseModel):
    """单笔银行账户流水（演示默认全部为模拟数据）。"""

    tx_id: str
    account_id: str
    account_name: str
    counterparty: str
    direction: TxDirection
    amount_usd: float = Field(gt=0.0)
    currency: str = "USD"
    timestamp: str
    channel: TxChannel
    memo: str = ""
    is_simulated: bool = True

    @field_validator("tx_id", "account_id", "account_name", "counterparty")
    @classmethod
    def _non_empty_text(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("字段不能为空")
        return cleaned

    @field_validator("timestamp")
    @classmethod
    def _valid_iso_timestamp(cls, v: str) -> str:
        dt = _parse_hk_datetime(v.strip())
        return _format_hk_iso(dt)


class AmlRuleConfig(BaseModel):
    """可配置的反洗钱规则阈值。"""

    structuring_threshold_usd: float = Field(default=10000.0, gt=0.0)
    structuring_min_ratio: float = Field(default=0.5, gt=0.0, lt=1.0)
    structuring_min_count: int = Field(default=3, ge=2)
    structuring_window_hours: int = Field(default=24, ge=1)
    pass_through_min_inflow_usd: float = Field(default=20000.0, gt=0.0)
    pass_through_window_minutes: int = Field(default=120, ge=1)
    pass_through_min_ratio: float = Field(default=0.85, gt=0.0, le=1.0)
    late_night_start_hour: int = Field(default=0, ge=0, le=23)
    late_night_end_hour: int = Field(default=5, ge=0, le=23)
    late_night_min_amount_usd: float = Field(default=50000.0, gt=0.0)
    late_night_avg_multiple: float = Field(default=3.0, gt=0.0)


class SuspiciousCase(BaseModel):
    """可疑交易监测命中案例（强制要求人工合规复核）。"""

    case_id: str
    rule_code: AmlRuleCode
    rule_label: str
    risk_level: AmlRiskLevel
    account_id: str
    account_name: str
    title: str
    summary: str
    total_amount_usd: float = Field(ge=0.0)
    detected_at: str
    occurred_at: str
    matched_tx_ids: list[str] = Field(default_factory=list)
    matched_transactions: list[BankTransaction] = Field(default_factory=list)
    requires_human_review: bool = True
    human_confirm_items: list[dict[str, Any]] = Field(default_factory=list)
    action_recommendations: list[str] = Field(default_factory=list)
    is_simulated: bool = True
    review_status: AmlReviewStatus = "pending"
    review_record: dict[str, Any] | None = None


# ───────────────────────── 2. 规则说明与合规核对清单 ─────────────────────────


def list_rule_definitions(config: AmlRuleConfig | None = None) -> list[dict[str, Any]]:
    """返回 3 条 AML 规则的结构化定义，供前端规则概览条与 API 使用。"""
    cfg = config or AmlRuleConfig()
    min_structuring_single = round(
        cfg.structuring_threshold_usd * cfg.structuring_min_ratio, 2
    )
    return [
        {
            "rule_code": "structuring",
            "rule_label": RULE_LABELS["structuring"],
            "description": (
                f"{cfg.structuring_window_hours} 小时滚动窗口内同一账户连续 "
                f"≥{cfg.structuring_min_count} 笔转出，单笔位于 "
                f"${min_structuring_single:,.0f}–${cfg.structuring_threshold_usd:,.0f}（不含上限）"
                f"且累计 ≥${cfg.structuring_threshold_usd:,.0f}，疑似规避大额申报门槛。"
            ),
            "thresholds": {
                "threshold_usd": cfg.structuring_threshold_usd,
                "min_single_usd": min_structuring_single,
                "min_count": cfg.structuring_min_count,
                "window_hours": cfg.structuring_window_hours,
            },
        },
        {
            "rule_code": "rapid_pass_through",
            "rule_label": RULE_LABELS["rapid_pass_through"],
            "description": (
                f"账户收到 ≥${cfg.pass_through_min_inflow_usd:,.0f} 转入后，"
                f"{cfg.pass_through_window_minutes} 分钟内向外部对手方转出 "
                f"≥{cfg.pass_through_min_ratio * 100:.0f}% 资金，呈现典型过桥/快进快出特征。"
            ),
            "thresholds": {
                "min_inflow_usd": cfg.pass_through_min_inflow_usd,
                "window_minutes": cfg.pass_through_window_minutes,
                "min_ratio": cfg.pass_through_min_ratio,
            },
        },
        {
            "rule_code": "late_night_large",
            "rule_label": RULE_LABELS["late_night_large"],
            "description": (
                f"香港时间（+08:00）{cfg.late_night_start_hour:02d}:00–"
                f"{cfg.late_night_end_hour:02d}:00 发生 ≥${cfg.late_night_min_amount_usd:,.0f} "
                f"转出，且达到该账户日间转出均值的 {cfg.late_night_avg_multiple:.1f} 倍以上。"
            ),
            "thresholds": {
                "start_hour": cfg.late_night_start_hour,
                "end_hour": cfg.late_night_end_hour,
                "min_amount_usd": cfg.late_night_min_amount_usd,
                "avg_multiple": cfg.late_night_avg_multiple,
            },
        },
    ]


def _build_confirm_items(case_id: str, rule_code: AmlRuleCode) -> list[dict[str, Any]]:
    templates: dict[AmlRuleCode, list[tuple[str, str]]] = {
        "structuring": [
            (
                "high_risk",
                "核对账户 KYC 经营规模与多笔拆分收款对手方是否存在关联关系",
            ),
            (
                "missing_data",
                "查验 24 小时内多笔贴近门槛转出的贸易合同、发票或真实用途证明",
            ),
            (
                "high_risk",
                "评估是否触发香港联合财富情报组（JFIU）可疑交易报告（STR）上报要求",
            ),
        ],
        "rapid_pass_through": [
            (
                "high_risk",
                "核验大额转入资金来源方身份并完成反洗钱/制裁名单筛查",
            ),
            (
                "missing_data",
                "核查 120 分钟内高比例转出至外部收款方的真实商业背景与单据",
            ),
            (
                "high_risk",
                "确认是否需由合规官审批临时交易限额观察并留存人工复核记录",
            ),
        ],
        "late_night_large": [
            (
                "high_risk",
                "回访核实深夜大额转出指令是否为客户本人授权（排除盗用或社工欺诈）",
            ),
            (
                "high_risk",
                "审查跨境收款方司法辖区与通道风险等级并排查高风险对手方",
            ),
            (
                "missing_data",
                "比对账户历史经营时段与近期业务变更，决定是否升级合规部门研判",
            ),
        ],
    }
    return [
        {
            "id": f"{case_id}_hc_{idx}",
            "reason_type": reason_type,
            "text": text,
            "checked": False,
        }
        for idx, (reason_type, text) in enumerate(templates[rule_code], start=1)
    ]


def _build_recommendations(rule_code: AmlRuleCode) -> list[str]:
    recs: dict[AmlRuleCode, list[str]] = {
        "structuring": [
            "将关联账户近 30 日拆分转出流水纳入增强尽职调查（EDD），排查化整为零模式",
            "要求客户经理补充收款对手方贸易单据与实际受益人信息，严禁未经人工复核自动冻结账户",
            "如核查无法解释拆分合理性，由合规复核员签批并按流程升级提交 STR 研判",
        ],
        "rapid_pass_through": [
            "追踪上游入账方与下游外转对手方资金链路，排查空壳公司或地下汇兑过桥特征",
            "调取该账户近 90 日留存余额与资金周转率，与同业正常企业结算基线比对",
            "经合规官人工复核确认异常后，采取分级限额观察或升级合规上报措施",
        ],
        "late_night_large": [
            "立即复核登录设备指纹、IP 属地及双因素认证日志，确认是否存在非本人操作风险",
            "对比客户既往日间交易习惯与本次深夜转出对手方属性，补充大额用途核验材料",
            "完成人工合规复核并留痕后，决定维持正常放行、列入重点监测或升级上报",
        ],
    }
    return list(recs[rule_code])


# ───────────────────────── 3. 确定性模拟香港银行流水 ─────────────────────────


def get_simulated_transactions() -> list[BankTransaction]:
    """返回确定性合成的香港银行模拟交易流水（零真实 PII，is_simulated=True）。

    包含 4 个明显合成账户：
    - SIM-HK-8801：常规日间基线 + 2026-04-15 拆分转账（命中 structuring）
    - SIM-HK-8802：常规日间基线 + 2026-04-15 快进快出（命中 rapid_pass_through）
    - SIM-HK-8803：常规日间基线 + 2026-04-15 深夜大额（命中 late_night_large）
    - SIM-HK-8804：正常企业与财富管理对照组（0 误报，不命中任何规则）
    """
    rows: list[dict[str, Any]] = [
        # ── SIM-HK-8801（拆分转账演示账户）──
        {
            "tx_id": "SIM-TX-1001",
            "account_id": "SIM-HK-8801",
            "account_name": "模拟账户·港岛跨境贸易样本 A",
            "counterparty": "SIM-CP-SUPPLIER-HK01（模拟本地物流商）",
            "direction": "out",
            "amount_usd": 3200.0,
            "currency": "USD",
            "timestamp": "2026-04-12T10:30:00+08:00",
            "channel": "FPS",
            "memo": "模拟日常仓储物流结算",
        },
        {
            "tx_id": "SIM-TX-1002",
            "account_id": "SIM-HK-8801",
            "account_name": "模拟账户·港岛跨境贸易样本 A",
            "counterparty": "SIM-CP-CLIENT-HK02（模拟批发采购方）",
            "direction": "in",
            "amount_usd": 16500.0,
            "currency": "USD",
            "timestamp": "2026-04-13T14:20:00+08:00",
            "channel": "CHATS",
            "memo": "模拟季度货款回笼",
        },
        {
            "tx_id": "SIM-TX-1003",
            "account_id": "SIM-HK-8801",
            "account_name": "模拟账户·港岛跨境贸易样本 A",
            "counterparty": "SIM-CP-SPLIT-01（模拟境外个人账户甲）",
            "direction": "out",
            "amount_usd": 9200.0,
            "currency": "USD",
            "timestamp": "2026-04-15T09:15:00+08:00",
            "channel": "FPS",
            "memo": "模拟咨询服务拆分款-1",
        },
        {
            "tx_id": "SIM-TX-1004",
            "account_id": "SIM-HK-8801",
            "account_name": "模拟账户·港岛跨境贸易样本 A",
            "counterparty": "SIM-CP-SPLIT-02（模拟境外个人账户乙）",
            "direction": "out",
            "amount_usd": 9500.0,
            "currency": "USD",
            "timestamp": "2026-04-15T11:40:00+08:00",
            "channel": "CHATS",
            "memo": "模拟咨询服务拆分款-2",
        },
        {
            "tx_id": "SIM-TX-1005",
            "account_id": "SIM-HK-8801",
            "account_name": "模拟账户·港岛跨境贸易样本 A",
            "counterparty": "SIM-CP-SPLIT-03（模拟离岸贸易商丙）",
            "direction": "out",
            "amount_usd": 8800.0,
            "currency": "USD",
            "timestamp": "2026-04-15T14:05:00+08:00",
            "channel": "FPS",
            "memo": "模拟咨询服务拆分款-3",
        },
        {
            "tx_id": "SIM-TX-1006",
            "account_id": "SIM-HK-8801",
            "account_name": "模拟账户·港岛跨境贸易样本 A",
            "counterparty": "SIM-CP-SPLIT-04（模拟离岸贸易商丁）",
            "direction": "out",
            "amount_usd": 9100.0,
            "currency": "USD",
            "timestamp": "2026-04-15T16:30:00+08:00",
            "channel": "CHATS",
            "memo": "模拟咨询服务拆分款-4",
        },
        # ── SIM-HK-8802（快进快出演示账户）──
        {
            "tx_id": "SIM-TX-2001",
            "account_id": "SIM-HK-8802",
            "account_name": "模拟账户·九龙离岸结算样本 B",
            "counterparty": "SIM-CP-OFFICE-HK03（模拟写字楼物业）",
            "direction": "out",
            "amount_usd": 12000.0,
            "currency": "USD",
            "timestamp": "2026-04-13T11:00:00+08:00",
            "channel": "CHATS",
            "memo": "模拟月度办公租赁与运营费",
        },
        {
            "tx_id": "SIM-TX-2002",
            "account_id": "SIM-HK-8802",
            "account_name": "模拟账户·九龙离岸结算样本 B",
            "counterparty": "SIM-CP-OFFSHORE-IN01（模拟离岸空壳汇入方）",
            "direction": "in",
            "amount_usd": 120000.0,
            "currency": "USD",
            "timestamp": "2026-04-15T10:05:00+08:00",
            "channel": "SWIFT",
            "memo": "模拟跨境贸易大额预收款",
        },
        {
            "tx_id": "SIM-TX-2003",
            "account_id": "SIM-HK-8802",
            "account_name": "模拟账户·九龙离岸结算样本 B",
            "counterparty": "SIM-CP-EXT-OUT01（模拟境外第三方结算行甲）",
            "direction": "out",
            "amount_usd": 62000.0,
            "currency": "USD",
            "timestamp": "2026-04-15T10:42:00+08:00",
            "channel": "CHATS",
            "memo": "模拟即时外转划拨-1",
        },
        {
            "tx_id": "SIM-TX-2004",
            "account_id": "SIM-HK-8802",
            "account_name": "模拟账户·九龙离岸结算样本 B",
            "counterparty": "SIM-CP-EXT-OUT02（模拟境外第三方结算行乙）",
            "direction": "out",
            "amount_usd": 50000.0,
            "currency": "USD",
            "timestamp": "2026-04-15T11:18:00+08:00",
            "channel": "WIRE",
            "memo": "模拟即时外转划拨-2",
        },
        # ── SIM-HK-8803（深夜大额演示账户）──
        {
            "tx_id": "SIM-TX-3001",
            "account_id": "SIM-HK-8803",
            "account_name": "模拟账户·中环私人财富样本 C",
            "counterparty": "SIM-CP-BROKER-HK01（模拟本地券商托管户）",
            "direction": "out",
            "amount_usd": 14000.0,
            "currency": "USD",
            "timestamp": "2026-04-11T10:15:00+08:00",
            "channel": "CHATS",
            "memo": "模拟常规投资组合申购",
        },
        {
            "tx_id": "SIM-TX-3002",
            "account_id": "SIM-HK-8803",
            "account_name": "模拟账户·中环私人财富样本 C",
            "counterparty": "SIM-CP-INSURE-HK02（模拟保险财富管理户）",
            "direction": "out",
            "amount_usd": 16000.0,
            "currency": "USD",
            "timestamp": "2026-04-12T15:10:00+08:00",
            "channel": "FPS",
            "memo": "模拟常规保单缴费",
        },
        {
            "tx_id": "SIM-TX-3003",
            "account_id": "SIM-HK-8803",
            "account_name": "模拟账户·中环私人财富样本 C",
            "counterparty": "SIM-CP-FUND-HK03（模拟美元货币基金户）",
            "direction": "out",
            "amount_usd": 15000.0,
            "currency": "USD",
            "timestamp": "2026-04-13T11:35:00+08:00",
            "channel": "CHATS",
            "memo": "模拟日间流动性配置",
        },
        {
            "tx_id": "SIM-TX-3004",
            "account_id": "SIM-HK-8803",
            "account_name": "模拟账户·中环私人财富样本 C",
            "counterparty": "SIM-CP-HIGHRISK-OTC（模拟境外高风险场外通道）",
            "direction": "out",
            "amount_usd": 88000.0,
            "currency": "USD",
            "timestamp": "2026-04-15T02:18:00+08:00",
            "channel": "SWIFT",
            "memo": "模拟非营业时段跨境大额调拨",
        },
        # ── SIM-HK-8804（正常企业与财富管理对照组，0 命中）──
        {
            "tx_id": "SIM-TX-4001",
            "account_id": "SIM-HK-8804",
            "account_name": "模拟账户·尖沙咀常规运营样本 D",
            "counterparty": "SIM-CP-CUST-HK09（模拟零售收单结算）",
            "direction": "in",
            "amount_usd": 25000.0,
            "currency": "USD",
            "timestamp": "2026-04-14T09:30:00+08:00",
            "channel": "FPS",
            "memo": "模拟门店营业回款",
        },
        {
            "tx_id": "SIM-TX-4002",
            "account_id": "SIM-HK-8804",
            "account_name": "模拟账户·尖沙咀常规运营样本 D",
            "counterparty": "SIM-CP-PAYROLL-HK10（模拟薪资代发专户）",
            "direction": "out",
            "amount_usd": 18000.0,
            "currency": "USD",
            "timestamp": "2026-04-14T15:45:00+08:00",
            "channel": "CHATS",
            "memo": "模拟常规员工发薪（间隔超 6 小时且比例低于 85%）",
        },
        {
            "tx_id": "SIM-TX-4003",
            "account_id": "SIM-HK-8804",
            "account_name": "模拟账户·尖沙咀常规运营样本 D",
            "counterparty": "SIM-CP-VENDOR-HK11（模拟常规供应商甲）",
            "direction": "out",
            "amount_usd": 6200.0,
            "currency": "USD",
            "timestamp": "2026-04-15T10:20:00+08:00",
            "channel": "FPS",
            "memo": "模拟常规采购结算-1（仅 2 笔不构成拆分）",
        },
        {
            "tx_id": "SIM-TX-4004",
            "account_id": "SIM-HK-8804",
            "account_name": "模拟账户·尖沙咀常规运营样本 D",
            "counterparty": "SIM-CP-VENDOR-HK12（模拟常规供应商乙）",
            "direction": "out",
            "amount_usd": 7100.0,
            "currency": "USD",
            "timestamp": "2026-04-15T13:50:00+08:00",
            "channel": "FPS",
            "memo": "模拟常规采购结算-2",
        },
        {
            "tx_id": "SIM-TX-4005",
            "account_id": "SIM-HK-8804",
            "account_name": "模拟账户·尖沙咀常规运营样本 D",
            "counterparty": "SIM-CP-TREASURY-HK13（模拟企业定存专户）",
            "direction": "out",
            "amount_usd": 55000.0,
            "currency": "USD",
            "timestamp": "2026-04-15T14:10:00+08:00",
            "channel": "WIRE",
            "memo": "模拟日间正常大额资金归集",
        },
    ]
    txs = [BankTransaction(**row, is_simulated=True) for row in rows]
    txs.sort(key=lambda t: (_parse_hk_datetime(t.timestamp), t.tx_id))
    return txs


# ───────────────────────── 4. 三条确定性检测规则 ─────────────────────────


def _detect_structuring(
    account_txs: list[tuple[datetime, BankTransaction]],
    cfg: AmlRuleConfig,
    detected_at: str,
) -> list[SuspiciousCase]:
    min_single = cfg.structuring_threshold_usd * cfg.structuring_min_ratio
    max_single = cfg.structuring_threshold_usd
    window_delta = timedelta(hours=cfg.structuring_window_hours)

    candidates = [
        (dt, tx)
        for dt, tx in account_txs
        if tx.direction == "out" and min_single <= tx.amount_usd < max_single
    ]
    if len(candidates) < cfg.structuring_min_count:
        return []

    best_by_day: dict[str, list[tuple[datetime, BankTransaction]]] = {}
    left = 0
    for right in range(len(candidates)):
        right_dt = candidates[right][0]
        while right_dt - candidates[left][0] > window_delta:
            left += 1
        window = candidates[left : right + 1]
        if len(window) < cfg.structuring_min_count:
            continue
        window_sum = sum(tx.amount_usd for _, tx in window)
        if window_sum < cfg.structuring_threshold_usd:
            continue
        day_str = right_dt.date().isoformat()
        prev = best_by_day.get(day_str)
        if prev is None or (
            len(window),
            sum(t.amount_usd for _, t in window),
        ) > (len(prev), sum(t.amount_usd for _, t in prev)):
            best_by_day[day_str] = list(window)

    cases: list[SuspiciousCase] = []
    for day_str in sorted(best_by_day):
        window = best_by_day[day_str]
        matched_txs = [tx for _, tx in window]
        first_dt = window[0][0]
        last_dt = window[-1][0]
        total = round(sum(tx.amount_usd for tx in matched_txs), 2)
        span_hours = round((last_dt - first_dt).total_seconds() / 3600.0, 2)
        acct_id = matched_txs[0].account_id
        acct_name = matched_txs[0].account_name
        day_compact = day_str.replace("-", "")
        case_id = f"aml_{day_compact}_{acct_id}_structuring"
        risk_level: AmlRiskLevel = (
            "HIGH"
            if (
                len(matched_txs) >= cfg.structuring_min_count + 1
                or total >= cfg.structuring_threshold_usd * 2.5
            )
            else "MEDIUM"
        )
        cases.append(
            SuspiciousCase(
                case_id=case_id,
                rule_code="structuring",
                rule_label=RULE_LABELS["structuring"],
                risk_level=risk_level,
                account_id=acct_id,
                account_name=acct_name,
                title=f"【拆分转账预警】{acct_id} 在 {span_hours:.1f} 小时内连续 {len(matched_txs)} 笔贴槛转出",
                summary=(
                    f"{acct_name}（{acct_id}）在 {span_hours:.1f} 小时内发起 {len(matched_txs)} 笔转出，"
                    f"单笔均位于 ${min_single:,.0f}–${max_single:,.0f} 区间，累计 ${total:,.2f}，"
                    f"疑似规避 ${max_single:,.0f} 报告门槛（模拟数据，需人工合规复核）。"
                ),
                total_amount_usd=total,
                detected_at=detected_at,
                occurred_at=_format_hk_iso(last_dt),
                matched_tx_ids=[tx.tx_id for tx in matched_txs],
                matched_transactions=matched_txs,
                requires_human_review=True,
                human_confirm_items=_build_confirm_items(case_id, "structuring"),
                action_recommendations=_build_recommendations("structuring"),
                is_simulated=all(tx.is_simulated for tx in matched_txs),
            )
        )
    return cases


def _detect_rapid_pass_through(
    account_txs: list[tuple[datetime, BankTransaction]],
    cfg: AmlRuleConfig,
    detected_at: str,
) -> list[SuspiciousCase]:
    window_delta = timedelta(minutes=cfg.pass_through_window_minutes)
    inflows = [
        (dt, tx)
        for dt, tx in account_txs
        if tx.direction == "in" and tx.amount_usd >= cfg.pass_through_min_inflow_usd
    ]
    outflows = [
        (dt, tx)
        for dt, tx in account_txs
        if tx.direction == "out"
        and tx.counterparty.strip() not in (tx.account_id, tx.account_name)
    ]
    if not inflows or not outflows:
        return []

    best_by_day: dict[
        str,
        tuple[
            datetime,
            BankTransaction,
            list[tuple[datetime, BankTransaction]],
            float,
            float,
        ],
    ] = {}

    for in_dt, in_tx in inflows:
        window_outs = [
            (out_dt, out_tx)
            for out_dt, out_tx in outflows
            if timedelta(0) <= (out_dt - in_dt) <= window_delta
        ]
        if not window_outs:
            continue
        out_sum = sum(tx.amount_usd for _, tx in window_outs)
        ratio = out_sum / in_tx.amount_usd
        if ratio < cfg.pass_through_min_ratio:
            continue
        last_out_dt = window_outs[-1][0]
        day_str = last_out_dt.date().isoformat()
        prev = best_by_day.get(day_str)
        if prev is None or out_sum > prev[3]:
            best_by_day[day_str] = (in_dt, in_tx, window_outs, out_sum, ratio)

    cases: list[SuspiciousCase] = []
    for day_str in sorted(best_by_day):
        in_dt, in_tx, window_outs, out_sum, ratio = best_by_day[day_str]
        last_out_dt = window_outs[-1][0]
        elapsed_min = round((last_out_dt - in_dt).total_seconds() / 60.0, 1)
        matched_pairs = sorted(
            [(in_dt, in_tx), *window_outs], key=lambda item: (item[0], item[1].tx_id)
        )
        matched_txs = [tx for _, tx in matched_pairs]
        acct_id = in_tx.account_id
        acct_name = in_tx.account_name
        day_compact = day_str.replace("-", "")
        case_id = f"aml_{day_compact}_{acct_id}_rapid_pass_through"
        risk_level: AmlRiskLevel = (
            "HIGH" if (ratio >= 0.9 or in_tx.amount_usd >= 50000.0) else "MEDIUM"
        )
        cases.append(
            SuspiciousCase(
                case_id=case_id,
                rule_code="rapid_pass_through",
                rule_label=RULE_LABELS["rapid_pass_through"],
                risk_level=risk_level,
                account_id=acct_id,
                account_name=acct_name,
                title=f"【快进快出预警】{acct_id} 大额入账后 {elapsed_min:.0f} 分钟内转出 {ratio * 100:.1f}%",
                summary=(
                    f"{acct_name}（{acct_id}）收到 ${in_tx.amount_usd:,.2f} 转入后，"
                    f"仅 {elapsed_min:.0f} 分钟内经 {len(window_outs)} 笔向外部对手方累计转出 "
                    f"${out_sum:,.2f}（占比 {ratio * 100:.1f}%），符合快进快出异常特征"
                    f"（模拟数据，需人工合规复核）。"
                ),
                total_amount_usd=round(out_sum, 2),
                detected_at=detected_at,
                occurred_at=_format_hk_iso(last_out_dt),
                matched_tx_ids=[tx.tx_id for tx in matched_txs],
                matched_transactions=matched_txs,
                requires_human_review=True,
                human_confirm_items=_build_confirm_items(case_id, "rapid_pass_through"),
                action_recommendations=_build_recommendations("rapid_pass_through"),
                is_simulated=all(tx.is_simulated for tx in matched_txs),
            )
        )
    return cases


def _detect_late_night_large(
    account_txs: list[tuple[datetime, BankTransaction]],
    cfg: AmlRuleConfig,
    detected_at: str,
) -> list[SuspiciousCase]:
    outgoing = [(dt, tx) for dt, tx in account_txs if tx.direction == "out"]
    if not outgoing:
        return []

    daytime_amounts = [
        tx.amount_usd
        for dt, tx in outgoing
        if not _is_late_night(dt, cfg.late_night_start_hour, cfg.late_night_end_hour)
    ]
    daytime_avg = (
        sum(daytime_amounts) / len(daytime_amounts) if daytime_amounts else None
    )

    by_day: dict[str, list[tuple[datetime, BankTransaction]]] = defaultdict(list)
    for dt, tx in outgoing:
        if not _is_late_night(dt, cfg.late_night_start_hour, cfg.late_night_end_hour):
            continue
        if tx.amount_usd < cfg.late_night_min_amount_usd:
            continue
        if (
            daytime_avg is not None
            and tx.amount_usd < daytime_avg * cfg.late_night_avg_multiple
        ):
            continue
        by_day[dt.date().isoformat()].append((dt, tx))

    cases: list[SuspiciousCase] = []
    for day_str in sorted(by_day):
        matched_pairs = sorted(
            by_day[day_str], key=lambda item: (item[0], item[1].tx_id)
        )
        matched_txs = [tx for _, tx in matched_pairs]
        last_dt = matched_pairs[-1][0]
        total = round(sum(tx.amount_usd for tx in matched_txs), 2)
        max_single = max(tx.amount_usd for tx in matched_txs)
        acct_id = matched_txs[0].account_id
        acct_name = matched_txs[0].account_name
        day_compact = day_str.replace("-", "")
        case_id = f"aml_{day_compact}_{acct_id}_late_night_large"
        multiple = (max_single / daytime_avg) if daytime_avg else None
        multiple_note = (
            f"为日间转出均值 ${daytime_avg:,.2f} 的 {multiple:.1f} 倍"
            if (daytime_avg is not None and multiple is not None)
            else f"且超过深夜大额门槛 ${cfg.late_night_min_amount_usd:,.0f}（无日间历史基线）"
        )
        risk_level: AmlRiskLevel = (
            "HIGH"
            if (
                total >= cfg.late_night_min_amount_usd * 1.5
                or (multiple is not None and multiple >= 5.0)
            )
            else "MEDIUM"
        )
        cases.append(
            SuspiciousCase(
                case_id=case_id,
                rule_code="late_night_large",
                rule_label=RULE_LABELS["late_night_large"],
                risk_level=risk_level,
                account_id=acct_id,
                account_name=acct_name,
                title=f"【深夜大额预警】{acct_id} 于 {last_dt.strftime('%H:%M')}（+08:00）异常大额转出 ${total:,.0f}",
                summary=(
                    f"{acct_name}（{acct_id}）在非营业时段（{last_dt.strftime('%H:%M')} +08:00）"
                    f"发生 {len(matched_txs)} 笔大额转出合计 ${total:,.2f}，{multiple_note}"
                    f"（模拟数据，需人工合规复核）。"
                ),
                total_amount_usd=total,
                detected_at=detected_at,
                occurred_at=_format_hk_iso(last_dt),
                matched_tx_ids=[tx.tx_id for tx in matched_txs],
                matched_transactions=matched_txs,
                requires_human_review=True,
                human_confirm_items=_build_confirm_items(case_id, "late_night_large"),
                action_recommendations=_build_recommendations("late_night_large"),
                is_simulated=all(tx.is_simulated for tx in matched_txs),
            )
        )
    return cases


def detect_suspicious_cases(
    transactions: list[BankTransaction],
    config: AmlRuleConfig | None = None,
    *,
    detected_at: str | None = None,
) -> list[SuspiciousCase]:
    """对输入交易流水运行全部 3 条 AML 确定性检测规则，返回去重后的可疑案例列表。"""
    cfg = config or AmlRuleConfig()
    ts_detected = detected_at or _now_iso()

    grouped: dict[str, list[tuple[datetime, BankTransaction]]] = defaultdict(list)
    for tx in transactions:
        grouped[tx.account_id].append((_parse_hk_datetime(tx.timestamp), tx))

    cases: list[SuspiciousCase] = []
    for account_id in sorted(grouped):
        acct_txs = sorted(
            grouped[account_id], key=lambda item: (item[0], item[1].tx_id)
        )
        cases.extend(_detect_structuring(acct_txs, cfg, ts_detected))
        cases.extend(_detect_rapid_pass_through(acct_txs, cfg, ts_detected))
        cases.extend(_detect_late_night_large(acct_txs, cfg, ts_detected))

    cases.sort(key=lambda c: (c.occurred_at, c.case_id), reverse=True)
    return cases


# ───────────────────────── 5. 主干事件接入钩子（供 A 接入） ─────────────────────────


def case_to_event_dict(case: SuspiciousCase) -> dict[str, Any]:
    """将 SuspiciousCase 转换为团队约定的 Event 字典契约（event_type=suspicious_transaction）。"""
    day_compact = case.occurred_at[:10].replace("-", "")
    return {
        "event_id": f"evt_{day_compact}_{case.account_id}_{case.rule_code}",
        "event_type": "suspicious_transaction",
        "symbol": None,
        "related_symbols": [],
        "occurred_at": case.occurred_at,
        "detected_at": case.detected_at,
        "title": case.title,
        "summary": case.summary,
        "source_name": AML_SOURCE_NAME,
        "source_url": "",
        "raw_data": {
            "is_simulated": True,
            "region": "HK",
            "case_id": case.case_id,
            "rule_code": case.rule_code,
            "rule_label": case.rule_label,
            "risk_level": case.risk_level,
            "account_id": case.account_id,
            "account_name": case.account_name,
            "total_amount_usd": case.total_amount_usd,
            "matched_tx_ids": list(case.matched_tx_ids),
            "requires_human_review": True,
            "human_confirm_items": [dict(item) for item in case.human_confirm_items],
            "action_recommendations": list(case.action_recommendations),
            "triggers": [f"aml_{case.rule_code}"],
            "review_status": case.review_status,
            "trading_day": case.occurred_at[:10],
        },
    }


def detect_suspicious_events(
    transactions: list[BankTransaction] | None = None,
    config: AmlRuleConfig | None = None,
) -> list[dict[str, Any]]:
    """便捷入口：检测流水并直接产出可供风险指挥中心/哨兵消费的 Event 字典列表。"""
    txs = get_simulated_transactions() if transactions is None else transactions
    cases = detect_suspicious_cases(txs, config=config)
    return [case_to_event_dict(c) for c in cases]


# ───────────────────────── 6. 轻量 SQLite 合规人工复核存储 ─────────────────────────


_AML_SCHEMA = """
CREATE TABLE IF NOT EXISTS aml_reviews (
    case_id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    checked_item_ids TEXT NOT NULL,
    operator TEXT NOT NULL,
    note TEXT NOT NULL,
    reviewed_at TEXT NOT NULL
);
"""


def default_aml_db_path() -> Path:
    env = os.environ.get("FINGENT_AML_DB", "").strip()
    return Path(env) if env else DEFAULT_AML_DB_PATH


def _row_to_review(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "case_id": str(row["case_id"]),
        "action": str(row["action"]),
        "checked_item_ids": json.loads(row["checked_item_ids"] or "[]"),
        "operator": str(row["operator"]),
        "note": str(row["note"]),
        "reviewed_at": str(row["reviewed_at"]),
    }


class AmlReviewStore:
    """独立轻量 SQLite 存储，持久化保存可疑交易案例的人工合规复核记录。"""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else default_aml_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as conn, conn:
            conn.executescript(_AML_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def save_review(
        self,
        case_id: str,
        *,
        action: AmlReviewAction,
        checked_item_ids: list[str] | None = None,
        operator: str = "合规复核员",
        note: str = "",
        reviewed_at: str | None = None,
    ) -> dict[str, Any]:
        ts = reviewed_at or _now_iso()
        clean_operator = operator.strip() or "合规复核员"
        clean_note = note.strip()
        checked = list(dict.fromkeys(checked_item_ids or []))
        with closing(self._conn()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO aml_reviews "
                "(case_id, action, checked_item_ids, operator, note, reviewed_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    case_id,
                    action,
                    json.dumps(checked, ensure_ascii=False),
                    clean_operator,
                    clean_note,
                    ts,
                ),
            )
        return {
            "case_id": case_id,
            "action": action,
            "checked_item_ids": checked,
            "operator": clean_operator,
            "note": clean_note,
            "reviewed_at": ts,
        }

    def get_review(self, case_id: str) -> dict[str, Any] | None:
        with closing(self._conn()) as conn:
            row = conn.execute(
                "SELECT * FROM aml_reviews WHERE case_id = ?", (case_id,)
            ).fetchone()
        return _row_to_review(row) if row is not None else None

    def list_reviews(self) -> dict[str, dict[str, Any]]:
        with closing(self._conn()) as conn:
            rows = conn.execute("SELECT * FROM aml_reviews").fetchall()
        return {str(r["case_id"]): _row_to_review(r) for r in rows}

    def apply_reviews(self, cases: list[SuspiciousCase]) -> list[SuspiciousCase]:
        """将已持久化的人工复核决策合并回案例列表（返回更新后的副本列表）。"""
        reviews = self.list_reviews()
        merged: list[SuspiciousCase] = []
        for case in cases:
            review = reviews.get(case.case_id)
            if review is None:
                merged.append(case)
                continue
            checked_set = set(review["checked_item_ids"])
            updated_items = [
                {**item, "checked": item.get("id") in checked_set}
                for item in case.human_confirm_items
            ]
            action_val = review["action"]
            status: AmlReviewStatus = (
                action_val
                if action_val in ("confirmed_suspicious", "escalated", "dismissed")
                else "pending"
            )
            merged.append(
                case.model_copy(
                    update={
                        "review_status": status,
                        "review_record": review,
                        "human_confirm_items": updated_items,
                    }
                )
            )
        return merged
