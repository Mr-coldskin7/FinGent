"""银行反洗钱（AML）可疑交易监测演示模块（完全模拟数据，独立可接入）。

设计要点：
- 全量使用明显合成的香港银行模拟流水（SIM-HK-8801 ~ SIM-HK-8804），零真实客户信息，全部标记 is_simulated=True；
- 严格遵循香港银行清算与监管实务：
  - 香港转数快（FPS）仅用于 HKD / CNH（CNY）结算，美元（USD）走香港美元即时支付结算系统（USD CHATS）、SWIFT 或电汇（WIRE）；
  - 区分行内交易监测规则阈值（如 $10,000 / 约 HK$78,000）与香港《打击洗钱及恐怖分子资金筹集条例》（第 615 章）非经常交易尽职审查（CDD）基准 HK$120,000，明确联合财富情报组（JFIU）可疑交易报告（STR）按可疑性质判定、不设固定金额下限；
- 3 条确定性可疑交易检测规则（统一排除同名/同账号内部互转）：
  1. 拆分转账（structuring）：24 小时滚动窗口内同一账户向外部对手方 >= 3 笔单笔在 [threshold*0.5, threshold) 的转出，且累计 >= threshold；
  2. 快进快出（rapid_pass_through）：单笔外部转入 >= $20,000 后 120 分钟内按 FIFO 配对向外部对手方累计过桥转出 >= 85%（单笔入账过桥占比封顶 100%，不重复计入同一笔转出）；
  3. 深夜大额（late_night_large）：香港时间（+08:00）00:00-05:00 向外部对手方单笔转出 >= $50,000，且达到该笔发生前账户历史日间转出均值 3 倍（无历史日间基线时单笔 >= $50,000，严禁引入未来日期数据）；
- 提供面向 1 号/2 号主干的事件适配钩子 `case_to_event_dict` / `detect_suspicious_events`，事件契约对齐团队约定；
- 提供按账号隔离（`owner`）的轻量 SQLite 复核留痕存储 `AmlReviewStore`（WAL 模式 + busy_timeout，支持 `FINGENT_AML_DB` 环境变量测试隔离）。
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AML_DB_PATH = PROJECT_ROOT / "memory" / "aml_demo.db"
HK_TZ = timezone(timedelta(hours=8))

TxDirection = Literal["in", "out"]
TxChannel = Literal["FPS", "SWIFT", "WIRE", "CHATS", "OTHER"]
SupportedCurrency = Literal["USD", "HKD", "CNH", "CNY"]
AmlRuleCode = Literal["structuring", "rapid_pass_through", "late_night_large"]
AmlRiskLevel = Literal["HIGH", "MEDIUM"]
AmlReviewStatus = Literal["pending", "confirmed_suspicious", "escalated", "dismissed"]
AmlReviewAction = Literal["confirmed_suspicious", "escalated", "dismissed"]

# 香港联系汇率与离岸人民币固定折算基准（用于多币种流水统一折算为 USD 监测口径）
_UNITS_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "HKD": 7.80,
    "CNH": 7.25,
    "CNY": 7.25,
}
FX_TO_USD: dict[str, float] = {
    code: 1.0 / units for code, units in _UNITS_PER_USD.items()
}

AML_SOURCE_NAME = "银行反洗钱规则引擎（模拟数据）"
AML_IMPORT_SOURCE = "银行反洗钱规则引擎（导入的流水）"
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


def _to_usd(amount: float, currency: str) -> float:
    raw = amount / _UNITS_PER_USD[currency]
    rounded = round(raw, 2)
    return rounded if rounded > 0.0 else round(raw, 6)


# ───────────────────────── 1. Pydantic v2 数据模型 ─────────────────────────


class BankTransaction(BaseModel):
    """单笔银行账户流水（演示默认全部为模拟数据，支持 USD / HKD / CNH / CNY 折算）。"""

    tx_id: str = Field(min_length=1, max_length=64)
    account_id: str = Field(min_length=1, max_length=64)
    account_name: str = Field(min_length=1, max_length=128)
    counterparty: str = Field(min_length=1, max_length=128)
    direction: TxDirection
    amount: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    amount_usd: float = Field(default=0.0, gt=0.0, allow_inf_nan=False)
    currency: SupportedCurrency = "USD"
    timestamp: str = Field(min_length=1, max_length=64)
    channel: TxChannel
    memo: str = Field(default="", max_length=500)
    is_simulated: bool = True

    @model_validator(mode="before")
    @classmethod
    def _normalize_currency_and_amounts(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)

        raw_ccy = out.get("currency", "USD")
        if not isinstance(raw_ccy, str) or not raw_ccy.strip():
            raise ValueError("currency 不能为空")
        ccy = raw_ccy.strip().upper()
        if ccy not in _UNITS_PER_USD:
            raise ValueError(f"不支持的币种: {raw_ccy}（仅支持 USD / HKD / CNH / CNY）")
        out["currency"] = ccy
        units_per_usd = _UNITS_PER_USD[ccy]

        raw_amount = out.get("amount")
        raw_amount_usd = out.get("amount_usd")
        if isinstance(raw_amount, bool) or isinstance(raw_amount_usd, bool):
            raise ValueError("交易金额必须为数值")
        if raw_amount is None and raw_amount_usd is None:
            raise ValueError("必须提供 amount 或 amount_usd")

        if raw_amount is not None:
            amt = float(raw_amount)
            if not math.isfinite(amt) or amt <= 0.0:
                raise ValueError("amount 必须为大于 0 的有限数值")
            computed_usd = _to_usd(amt, ccy)
            if raw_amount_usd is not None:
                given_usd = float(raw_amount_usd)
                if not math.isfinite(given_usd) or given_usd <= 0.0:
                    raise ValueError("amount_usd 必须为大于 0 的有限数值")
                tolerance = max(0.05, computed_usd * 1e-4)
                if abs(given_usd - computed_usd) > tolerance:
                    raise ValueError(
                        f"amount ({amt} {ccy}) 与 amount_usd ({given_usd} USD) 按汇率折算不一致"
                    )
            out["amount"] = round(amt, 2) if round(amt, 2) > 0.0 else amt
            out["amount_usd"] = computed_usd
        else:
            usd_val = float(raw_amount_usd)  # type: ignore[arg-type]
            if not math.isfinite(usd_val) or usd_val <= 0.0:
                raise ValueError("amount_usd 必须为大于 0 的有限数值")
            orig = round(usd_val * units_per_usd, 2)
            out["amount_usd"] = usd_val
            out["amount"] = orig if orig > 0.0 else round(usd_val * units_per_usd, 6)

        return out

    @field_validator(
        "tx_id",
        "account_id",
        "account_name",
        "counterparty",
        mode="before",
    )
    @classmethod
    def _non_empty_text(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                raise ValueError("字段不能为空")
            return cleaned
        return v

    @field_validator("memo", mode="before")
    @classmethod
    def _clean_memo(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @field_validator("timestamp")
    @classmethod
    def _valid_iso_timestamp(cls, v: str) -> str:
        dt = _parse_hk_datetime(v.strip())
        return _format_hk_iso(dt)

    def effective_usd_amount(self) -> float:
        """返回统一折算后的美元金额（USD 口径）。"""
        return self.amount_usd


def _is_self_transfer(tx: BankTransaction) -> bool:
    """判断是否为同一账户同名/同号内部划转（排除出可疑外部资金流转规则）。"""
    cp = tx.counterparty.strip().casefold()
    return cp in (
        tx.account_id.strip().casefold(),
        tx.account_name.strip().casefold(),
    )


class AmlRuleConfig(BaseModel):
    """可配置的反洗钱交易监测规则阈值。"""

    structuring_threshold_usd: float = Field(
        default=10000.0, gt=0.0, allow_inf_nan=False
    )
    structuring_min_ratio: float = Field(
        default=0.5, gt=0.0, lt=1.0, allow_inf_nan=False
    )
    structuring_min_count: int = Field(default=3, ge=2)
    structuring_window_hours: int = Field(default=24, ge=1)
    pass_through_min_inflow_usd: float = Field(
        default=20000.0, gt=0.0, allow_inf_nan=False
    )
    pass_through_window_minutes: int = Field(default=120, ge=1)
    pass_through_min_ratio: float = Field(
        default=0.85, gt=0.0, le=1.0, allow_inf_nan=False
    )
    late_night_start_hour: int = Field(default=0, ge=0, le=23)
    late_night_end_hour: int = Field(default=5, ge=0, le=23)
    late_night_min_amount_usd: float = Field(
        default=50000.0, gt=0.0, allow_inf_nan=False
    )
    late_night_avg_multiple: float = Field(default=3.0, gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_late_night_window(self) -> AmlRuleConfig:
        if self.late_night_start_hour == self.late_night_end_hour:
            raise ValueError(
                "late_night_start_hour 与 late_night_end_hour 不能相同（空深夜窗口无效）"
            )
        return self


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
    hkd_equiv = round(cfg.structuring_threshold_usd * _UNITS_PER_USD["HKD"])
    return [
        {
            "rule_code": "structuring",
            "rule_label": RULE_LABELS["structuring"],
            "description": (
                f"{cfg.structuring_window_hours} 小时滚动窗口内同一账户连续 "
                f"≥{cfg.structuring_min_count} 笔向外部对手方转出，单笔位于 "
                f"${min_structuring_single:,.0f}–${cfg.structuring_threshold_usd:,.0f}（不含上限）"
                f"且累计 ≥${cfg.structuring_threshold_usd:,.0f}（约 HK${hkd_equiv:,.0f} 行内交易监测规则阈值，"
                f"对照香港《打击洗钱条例》第 615 章 HK$120,000 非经常交易 CDD 基准；"
                f"香港 JFIU 可疑交易报告 STR 按可疑性质判定、不设固定金额下限）。"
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
                f"账户收到 ≥${cfg.pass_through_min_inflow_usd:,.0f} 外部转入后，"
                f"{cfg.pass_through_window_minutes} 分钟内按 FIFO 配对向外部对手方过桥转出 "
                f"≥{cfg.pass_through_min_ratio * 100:.0f}% 资金（单笔入账过桥占比封顶 100%），呈现典型快进快出特征。"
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
                f"{cfg.late_night_end_hour:02d}:00 向外部对手方单笔转出 ≥${cfg.late_night_min_amount_usd:,.0f}，"
                f"且单笔达到该笔发生前账户历史日间转出均值的 {cfg.late_night_avg_multiple:.1f} 倍以上。"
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
                "查验 24 小时内多笔贴近行内监测阈值（$10,000 / 约 HK$78,000，参照香港第 615 章 HK$120,000 CDD 基准）转出的贸易合同、发票或真实用途证明",
            ),
            (
                "high_risk",
                "依据香港《打击洗钱及恐怖分子资金筹集条例》（第 615 章）按可疑性质（无固定金额下限）评估是否向联合财富情报组（JFIU）提交可疑交易报告（STR）",
            ),
        ],
        "rapid_pass_through": [
            (
                "high_risk",
                "核验大额转入资金来源方身份并完成反洗钱/制裁名单筛查",
            ),
            (
                "missing_data",
                "核查 120 分钟内高比例过桥转出至外部收款方的真实商业背景与单据",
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
                "比对账户此前历史经营时段与近期业务变更，决定是否升级合规部门研判",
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
            "将关联账户近 30 日贴近行内监测阈值（$10,000 / 约 HK$78,000）的拆分转出流水纳入增强尽职审查（EDD），排查化整为零模式",
            "要求客户经理补充收款对手方贸易单据与实益拥有人信息，严禁未经人工复核自动冻结账户",
            "如核查无法解释拆分合理性，由洗钱报告主任（MLRO）/合规复核员依香港第 615 章可疑性质原则签批并评估向 JFIU 提交 STR",
        ],
        "rapid_pass_through": [
            "追踪上游入账方与下游外转对手方资金链路，排查空壳公司或地下汇兑过桥特征",
            "调取该账户近 90 日留存余额与资金周转率，与同业正常企业结算基线比对",
            "经合规官人工复核确认异常后，采取分级限额观察或按香港第 615 章流程升级提交 JFIU STR 研判",
        ],
        "late_night_large": [
            "立即复核登录设备指纹、IP 属地及双因素认证日志，确认是否存在非本人操作风险",
            "对比客户既往日间交易习惯与本次深夜转出对手方属性，补充大额用途核验材料",
            "完成人工合规复核并留痕后，决定维持正常放行、列入重点监测或升级 MLRO 评估 JFIU STR 上报",
        ],
    }
    return list(recs[rule_code])


# ───────────────────────── 3. 确定性模拟香港银行流水 ─────────────────────────


def get_simulated_transactions() -> list[BankTransaction]:
    """返回确定性合成的香港银行模拟交易流水（零真实 PII，is_simulated=True）。

    香港清算通道规范：
    - FPS（转数快）仅搭配 HKD 或 CNH；
    - USD 交易全部走香港 USD CHATS、SWIFT 或 WIRE，绝不与 FPS 混配。

    包含 4 个明显合成账户：
    - SIM-HK-8801：常规日间基线 + 2026-04-15 拆分转账（命中 structuring）
    - SIM-HK-8802：常规日间基线 + 2026-04-15 快进快出（命中 rapid_pass_through）
    - SIM-HK-8803：常规日间基线 + 2026-04-15 深夜大额（命中 late_night_large）
    - SIM-HK-8804：正常港币/离岸人民币 FPS 与美元企业结算对照组（0 误报，不命中任何规则）
    """
    rows: list[dict[str, Any]] = [
        # ── SIM-HK-8801（拆分转账演示账户，美元走 CHATS / SWIFT）──
        {
            "tx_id": "SIM-TX-1001",
            "account_id": "SIM-HK-8801",
            "account_name": "模拟账户·港岛跨境贸易样本 A",
            "counterparty": "SIM-CP-SUPPLIER-HK01（模拟本地物流商）",
            "direction": "out",
            "amount_usd": 3200.0,
            "currency": "USD",
            "timestamp": "2026-04-12T10:30:00+08:00",
            "channel": "CHATS",
            "memo": "模拟日常仓储物流美元 CHATS 结算",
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
            "channel": "SWIFT",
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
            "channel": "SWIFT",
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
            "channel": "CHATS",
            "memo": "模拟常规美元保单 CHATS 缴费",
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
        # ── SIM-HK-8804（正常企业与财富管理对照组，HKD/CNH 转数快 FPS + USD CHATS/WIRE，0 命中）──
        {
            "tx_id": "SIM-TX-4001",
            "account_id": "SIM-HK-8804",
            "account_name": "模拟账户·尖沙咀常规运营样本 D",
            "counterparty": "SIM-CP-CUST-HK09（模拟零售收单结算）",
            "direction": "in",
            "amount": 195000.0,
            "currency": "HKD",
            "timestamp": "2026-04-14T09:30:00+08:00",
            "channel": "FPS",
            "memo": "模拟门店港币转数快营业回款（HK$195,000）",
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
            "amount": 48360.0,
            "currency": "HKD",
            "timestamp": "2026-04-15T10:20:00+08:00",
            "channel": "FPS",
            "memo": "模拟常规港币转数快采购结算-1（仅 2 笔不构成拆分）",
        },
        {
            "tx_id": "SIM-TX-4004",
            "account_id": "SIM-HK-8804",
            "account_name": "模拟账户·尖沙咀常规运营样本 D",
            "counterparty": "SIM-CP-VENDOR-HK12（模拟常规供应商乙）",
            "direction": "out",
            "amount": 51475.0,
            "currency": "CNH",
            "timestamp": "2026-04-15T13:50:00+08:00",
            "channel": "FPS",
            "memo": "模拟常规离岸人民币转数快采购结算-2",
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
        if tx.direction == "out"
        and not _is_self_transfer(tx)
        and min_single <= tx.effective_usd_amount() < max_single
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
        window_sum = sum(tx.effective_usd_amount() for _, tx in window)
        if window_sum < cfg.structuring_threshold_usd:
            continue
        day_str = right_dt.date().isoformat()
        prev = best_by_day.get(day_str)
        if prev is None or (
            len(window),
            sum(t.effective_usd_amount() for _, t in window),
        ) > (len(prev), sum(t.effective_usd_amount() for _, t in prev)):
            best_by_day[day_str] = list(window)

    cases: list[SuspiciousCase] = []
    hkd_equiv = round(max_single * _UNITS_PER_USD["HKD"])
    for day_str in sorted(best_by_day):
        window = best_by_day[day_str]
        matched_txs = [tx for _, tx in window]
        first_dt = window[0][0]
        last_dt = window[-1][0]
        total = round(sum(tx.effective_usd_amount() for tx in matched_txs), 2)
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
                    f"{acct_name}（{acct_id}）在 {span_hours:.1f} 小时内向外部对手方发起 {len(matched_txs)} 笔转出，"
                    f"单笔均位于 ${min_single:,.0f}–${max_single:,.0f} 区间，累计 ${total:,.2f}，"
                    f"疑似拆分规避行内交易监测规则阈值 ${max_single:,.0f}（约 HK${hkd_equiv:,.0f}；"
                    f"香港第 615 章非经常交易 CDD 基准为 HK$120,000，JFIU STR 按可疑性质判定无固定金额下限，需人工合规复核）。"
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
        if tx.direction == "in"
        and not _is_self_transfer(tx)
        and tx.effective_usd_amount() >= cfg.pass_through_min_inflow_usd
    ]
    outflows = [
        (dt, tx)
        for dt, tx in account_txs
        if tx.direction == "out" and not _is_self_transfer(tx)
    ]
    if not inflows or not outflows:
        return []

    # FIFO 追踪每笔外部转出的剩余可配对额度，杜绝同一笔转出被多笔入账重复计入，
    # 且单笔入账的过桥配对金额上限为该笔入账本身（占比严格 <= 100%）。
    remaining_out = [tx.effective_usd_amount() for _, tx in outflows]

    best_by_day: dict[
        str,
        tuple[
            datetime,
            BankTransaction,
            list[tuple[datetime, BankTransaction]],
            float,
            float,
            float,
        ],
    ] = {}

    for in_dt, in_tx in inflows:
        in_amt = in_tx.effective_usd_amount()
        needed = in_amt
        allocations: list[tuple[int, datetime, BankTransaction, float]] = []
        for idx, (out_dt, out_tx) in enumerate(outflows):
            if out_dt < in_dt:
                continue
            if out_dt - in_dt > window_delta:
                break
            if remaining_out[idx] <= 1e-9:
                continue
            take = min(remaining_out[idx], needed)
            if take > 1e-9:
                allocations.append((idx, out_dt, out_tx, take))
                needed -= take
            if needed <= 1e-9:
                break

        if not allocations:
            continue

        # 按时间顺序扣减该笔入账在窗口内实际占用的出账额度（严格 FIFO）
        for idx, _, _, take in allocations:
            remaining_out[idx] = max(0.0, remaining_out[idx] - take)

        allocated_sum = sum(take for _, _, _, take in allocations)
        ratio = min(1.0, allocated_sum / in_amt)
        if ratio + 1e-12 < cfg.pass_through_min_ratio:
            continue

        matched_outs = [(out_dt, out_tx) for _, out_dt, out_tx, _ in allocations]
        raw_out_sum = sum(tx.effective_usd_amount() for _, tx in matched_outs)
        last_out_dt = matched_outs[-1][0]
        day_str = last_out_dt.date().isoformat()
        prev = best_by_day.get(day_str)
        if prev is None or allocated_sum > prev[3]:
            best_by_day[day_str] = (
                in_dt,
                in_tx,
                matched_outs,
                allocated_sum,
                raw_out_sum,
                ratio,
            )

    cases: list[SuspiciousCase] = []
    for day_str in sorted(best_by_day):
        in_dt, in_tx, window_outs, allocated_sum, raw_out_sum, ratio = best_by_day[
            day_str
        ]
        in_amt = in_tx.effective_usd_amount()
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
            "HIGH" if (ratio >= 0.9 or in_amt >= 50000.0) else "MEDIUM"
        )
        if raw_out_sum > allocated_sum + 1e-6:
            summary_body = (
                f"{acct_name}（{acct_id}）收到 ${in_amt:,.2f} 转入后，"
                f"仅 {elapsed_min:.0f} 分钟内经 {len(window_outs)} 笔向外部对手方转出合计 ${raw_out_sum:,.2f}，"
                f"按 FIFO 配对其中 ${allocated_sum:,.2f} 属该笔入账过桥转出（占该笔入账 {ratio * 100:.1f}%，封顶 100%），"
                f"符合快进快出异常特征（模拟数据，需人工合规复核）。"
            )
        else:
            summary_body = (
                f"{acct_name}（{acct_id}）收到 ${in_amt:,.2f} 转入后，"
                f"仅 {elapsed_min:.0f} 分钟内经 {len(window_outs)} 笔向外部对手方累计转出 "
                f"${allocated_sum:,.2f}（占该笔入账 {ratio * 100:.1f}%），符合快进快出异常特征"
                f"（模拟数据，需人工合规复核）。"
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
                summary=summary_body,
                total_amount_usd=round(allocated_sum, 2),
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
    outgoing = [
        (dt, tx)
        for dt, tx in account_txs
        if tx.direction == "out" and not _is_self_transfer(tx)
    ]
    if not outgoing:
        return []

    daytime_outgoing = [
        (dt, tx)
        for dt, tx in outgoing
        if not _is_late_night(dt, cfg.late_night_start_hour, cfg.late_night_end_hour)
    ]

    # 严格防前视偏差（Anti-Lookahead）：每笔深夜转出仅使用时间戳严格早于它的历史日间转出均值
    by_day: dict[str, list[tuple[datetime, BankTransaction, float | None]]] = (
        defaultdict(list)
    )
    for night_dt, tx in outgoing:
        if not _is_late_night(
            night_dt, cfg.late_night_start_hour, cfg.late_night_end_hour
        ):
            continue
        amt = tx.effective_usd_amount()
        if amt < cfg.late_night_min_amount_usd:
            continue
        prior_daytime = [
            d_tx.effective_usd_amount()
            for d_dt, d_tx in daytime_outgoing
            if d_dt < night_dt
        ]
        prior_avg = (sum(prior_daytime) / len(prior_daytime)) if prior_daytime else None
        if prior_avg is not None and amt < prior_avg * cfg.late_night_avg_multiple:
            continue
        by_day[night_dt.date().isoformat()].append((night_dt, tx, prior_avg))

    cases: list[SuspiciousCase] = []
    for day_str in sorted(by_day):
        matched_entries = sorted(
            by_day[day_str], key=lambda item: (item[0], item[1].tx_id)
        )
        matched_txs = [tx for _, tx, _ in matched_entries]
        last_dt = matched_entries[-1][0]
        total = round(sum(tx.effective_usd_amount() for tx in matched_txs), 2)
        _, peak_tx, peak_avg = max(
            matched_entries,
            key=lambda item: (item[1].effective_usd_amount(), item[0]),
        )
        max_single = round(peak_tx.effective_usd_amount(), 2)
        acct_id = matched_txs[0].account_id
        acct_name = matched_txs[0].account_name
        day_compact = day_str.replace("-", "")
        case_id = f"aml_{day_compact}_{acct_id}_late_night_large"
        multiple = (max_single / peak_avg) if peak_avg else None
        if len(matched_txs) == 1:
            multiple_note = (
                f"单笔金额为该笔发生前历史日间转出均值 ${peak_avg:,.2f} 的 {multiple:.1f} 倍"
                if (peak_avg is not None and multiple is not None)
                else f"单笔金额超过深夜大额门槛 ${cfg.late_night_min_amount_usd:,.0f}（此前无日间历史基线）"
            )
        else:
            multiple_note = (
                f"其中单笔最高 ${max_single:,.2f} 为该笔发生前历史日间转出均值 ${peak_avg:,.2f} 的 {multiple:.1f} 倍"
                if (peak_avg is not None and multiple is not None)
                else f"其中单笔最高 ${max_single:,.2f} 超过深夜大额门槛 ${cfg.late_night_min_amount_usd:,.0f}（此前无日间历史基线）"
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
                    f"向外部对手方发生 {len(matched_txs)} 笔大额转出合计 ${total:,.2f}，{multiple_note}"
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

    grouped: dict[str, list[tuple[datetime, BankTransaction]]] = defaultdict(list)
    latest_dt: datetime | None = None
    for tx in transactions:
        dt = _parse_hk_datetime(tx.timestamp)
        grouped[tx.account_id].append((dt, tx))
        if latest_dt is None or dt > latest_dt:
            latest_dt = dt

    if detected_at is not None:
        ts_detected = _format_hk_iso(_parse_hk_datetime(detected_at))
    elif latest_dt is not None:
        ts_detected = _format_hk_iso(latest_dt + timedelta(minutes=1))
    else:
        ts_detected = _now_iso()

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
    imported = not case.is_simulated
    event_id = f"evt_{day_compact}_{case.account_id}_{case.rule_code}"
    if imported:  # new rows make a new case
        ids = "|".join([event_id, *case.matched_tx_ids])
        event_id = f"evt_{day_compact}_import_{sha256(ids.encode()).hexdigest()[:12]}"
    return {
        "event_id": event_id,
        "event_type": "suspicious_transaction",
        "symbol": None,
        "related_symbols": [],
        "occurred_at": case.occurred_at,
        "detected_at": case.detected_at,
        "title": case.title,
        "summary": case.summary,
        "source_name": AML_IMPORT_SOURCE if imported else AML_SOURCE_NAME,
        "source_url": "",
        "raw_data": {
            "is_simulated": case.is_simulated,
            "imported": imported,
            "region": "HK",
            "case_id": f"import:{event_id}" if imported else case.case_id,
            "matched_transactions": [
                t.model_dump(mode="json", exclude={"is_simulated"})
                for t in case.matched_transactions
            ],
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


_AML_SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS aml_reviews (
    owner TEXT NOT NULL DEFAULT '',
    case_id TEXT NOT NULL,
    action TEXT NOT NULL,
    checked_item_ids TEXT NOT NULL,
    operator TEXT NOT NULL,
    note TEXT NOT NULL,
    reviewed_at TEXT NOT NULL,
    PRIMARY KEY (owner, case_id)
);
"""

_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: dict[Path, tuple[int, int]] = {}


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
    """独立轻量 SQLite 存储，按账号（`owner`）隔离保存可疑交易案例的人工合规复核记录。"""

    def __init__(self, path: Path | str | None = None, owner: str = ""):
        self.owner = owner.strip()
        self.path = Path(path) if path is not None else default_aml_db_path()
        self._ensure_initialized()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _ensure_initialized(self) -> None:
        resolved = self.path.resolve()
        if resolved.exists():
            st = resolved.stat()
            if st.st_size > 0 and _INITIALIZED_DBS.get(resolved) == (
                st.st_ctime_ns,
                st.st_ino,
            ):
                return

        with _INIT_LOCK:
            if resolved.exists():
                st = resolved.stat()
                if st.st_size > 0 and _INITIALIZED_DBS.get(resolved) == (
                    st.st_ctime_ns,
                    st.st_ino,
                ):
                    return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._conn()) as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                info = conn.execute("PRAGMA table_info(aml_reviews)").fetchall()
                with conn:
                    if not info:
                        conn.execute(_AML_SCHEMA_V2)
                    else:
                        col_names = {str(r["name"]) for r in info}
                        pk_cols = {str(r["name"]) for r in info if int(r["pk"]) > 0}
                        if pk_cols != {"owner", "case_id"}:
                            owner_expr = (
                                "COALESCE(owner, '')" if "owner" in col_names else "''"
                            )
                            conn.execute(
                                """
                                CREATE TABLE aml_reviews_v2 (
                                    owner TEXT NOT NULL DEFAULT '',
                                    case_id TEXT NOT NULL,
                                    action TEXT NOT NULL,
                                    checked_item_ids TEXT NOT NULL,
                                    operator TEXT NOT NULL,
                                    note TEXT NOT NULL,
                                    reviewed_at TEXT NOT NULL,
                                    PRIMARY KEY (owner, case_id)
                                )
                                """
                            )
                            conn.execute(
                                f"""
                                INSERT OR REPLACE INTO aml_reviews_v2
                                    (owner, case_id, action, checked_item_ids, operator, note, reviewed_at)
                                SELECT {owner_expr}, case_id, action, checked_item_ids, operator, note, reviewed_at
                                FROM aml_reviews
                                """
                            )
                            conn.execute("DROP TABLE aml_reviews")
                            conn.execute(
                                "ALTER TABLE aml_reviews_v2 RENAME TO aml_reviews"
                            )
            st_after = resolved.stat()
            _INITIALIZED_DBS[resolved] = (st_after.st_ctime_ns, st_after.st_ino)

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
                "(owner, case_id, action, checked_item_ids, operator, note, reviewed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    self.owner,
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
                "SELECT * FROM aml_reviews WHERE owner = ? AND case_id = ?",
                (self.owner, case_id),
            ).fetchone()
        return _row_to_review(row) if row is not None else None

    def list_reviews(self) -> dict[str, dict[str, Any]]:
        with closing(self._conn()) as conn:
            rows = conn.execute(
                "SELECT * FROM aml_reviews WHERE owner = ?",
                (self.owner,),
            ).fetchall()
        return {str(r["case_id"]): _row_to_review(r) for r in rows}

    def apply_reviews(self, cases: list[SuspiciousCase]) -> list[SuspiciousCase]:
        """将当前账号已持久化的人工复核决策合并回案例列表（返回更新后的副本列表）。"""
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
