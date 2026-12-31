"""「CPI 之夜」统一数据格式契约（v1.0）Pydantic 数据模型。

涵盖：组合、关系图谱、事件、风险提示、会诊步骤、推送记录、回放文件，
供 1 号（风控大脑）、2 号（全天候哨兵）、3 号（指挥中心/静态站）、4 号（图谱与评测）共用。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RiskLevel = Literal["HIGH", "MEDIUM", "LOW"]
AlertStatus = Literal["pending", "confirmed", "ignored"]
EventType = Literal[
    "price_volume_anomaly",
    "macro_event",
    "filing_event",
    "news_event",
    "crypto_event",
    "suspicious_transaction",
]
HoldingRelation = Literal["direct", "indirect"]
NodeType = Literal["macro", "company", "sector", "portfolio"]
RelationType = Literal["impacts", "supplier_of", "belongs_to", "held_by"]
ConfirmReasonType = Literal[
    "high_risk",
    "agent_disagreement",
    "low_confidence",
    "missing_data",
]
ConsultationStepType = Literal[
    "tool_call",
    "finding",
    "debate",
    "stress_test",
    "vote_summary",
]
PushChannel = Literal["feishu", "wecom", "email", "dry_run"]
PushStatus = Literal["sent", "failed", "dry_run", "skipped"]
TimelineKind = Literal[
    "event",
    "correlation",
    "consultation_step",
    "alert",
    "push",
    "human_confirm_prompt",
    "evaluation",
]


def normalize_symbol(symbol: str | None) -> str | None:
    if symbol is None:
        return None
    cleaned = symbol.strip().upper()
    return cleaned or None


# ───────────────────────── 1. 组合与关系图谱 ─────────────────────────
class PortfolioHolding(BaseModel):
    symbol: str
    name: str
    weight: float = Field(ge=0.0, le=1.0)
    sector: str = ""

    @field_validator("symbol")
    @classmethod
    def _upper_symbol(cls, v: str) -> str:
        s = v.strip().upper()
        if not s:
            raise ValueError("symbol 不能为空")
        return s


class Portfolio(BaseModel):
    portfolio_id: str
    name: str
    category: str = "机构客户组合（样例）"
    aum_usd: float = Field(default=0.0, ge=0.0)
    max_single_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    max_sector_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    holdings: list[PortfolioHolding] = Field(default_factory=list)


class RelationEdge(BaseModel):
    edge_id: str
    source_id: str
    source_type: NodeType
    source_label: str
    target_id: str
    target_type: NodeType
    target_label: str
    relation_type: RelationType
    relation_label: str
    strength: Literal["high", "medium", "low"] = "medium"
    evidence_source: str = ""
    source_url: str = ""


# ───────────────────────── 2. 事件（2/4 号产出 → 1 号消费） ─────────────────────────
class Event(BaseModel):
    model_config = ConfigDict(extra="allow")

    event_id: str
    event_type: EventType
    symbol: str | None = None
    related_symbols: list[str] = Field(default_factory=list)
    title: str = ""
    summary: str = ""
    occurred_at: str
    detected_at: str
    source_name: str = ""
    source_url: str = ""
    raw_data: dict[str, Any] = Field(default_factory=dict)

    @field_validator("symbol")
    @classmethod
    def _clean_symbol(cls, v: str | None) -> str | None:
        return normalize_symbol(v)

    @model_validator(mode="after")
    def _simulation_badge(self) -> "Event":
        # Synthetic unless the record comes from a file that a person imported.
        if self.event_type == "suspicious_transaction":
            self.raw_data["is_simulated"] = self.raw_data.get("imported") is not True
        return self

    @field_validator("related_symbols")
    @classmethod
    def _clean_related(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for item in v:
            s = normalize_symbol(item)
            if s and s not in out:
                out.append(s)
        return out


class BrainInput(BaseModel):
    """传给 1 号风控大脑的统一输入包（兼顾实时运行与决赛外部事件注入）。"""

    portfolios: list[Portfolio] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    relations: list[RelationEdge] = Field(default_factory=list)


# ───────────────────────── 3. 风险提示与会诊（1 号产出 → 2/3 号消费） ─────────────────────────
class AffectedHolding(BaseModel):
    model_config = ConfigDict(extra="allow")

    portfolio_id: str
    portfolio_name: str
    symbol: str
    relation: HoldingRelation
    weight: float = Field(default=0.0, ge=0.0, le=1.0)
    transmission_path: list[str] = Field(default_factory=list)
    impact_note: str = ""


class HumanConfirmItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    reason_type: ConfirmReasonType = "high_risk"
    text: str
    checked: bool = False


class EvidenceItem(BaseModel):
    id: str
    title: str
    source_type: str = "market_data"
    url: str = ""
    published_at: str | None = None
    excerpt: str = ""


class AgentVoteItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    agent: str
    agent_label: str = ""
    vote: str
    risk_level: RiskLevel = "MEDIUM"
    target_position_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    summary: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class ConsultationStep(BaseModel):
    step_id: str
    timestamp: str
    agent: str
    agent_label: str = ""
    step_type: ConsultationStepType = "finding"
    title: str
    tool_name: str | None = None
    detail: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class ResolutionRecord(BaseModel):
    action: Literal["confirmed", "ignored"]
    operator: str = "风控经理"
    checked_item_ids: list[str] = Field(default_factory=list)
    note: str = ""
    reason: str = ""
    # Suspicious transactions have three outcomes; `action` alone would lose one.
    decision: Literal["confirmed_suspicious", "escalated", "dismissed"] | None = None
    resolved_at: str


class RiskAlert(BaseModel):
    model_config = ConfigDict(extra="allow")

    alert_id: str
    event_id: str
    symbol: str | None = None
    title: str = ""
    risk_level: RiskLevel
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    created_at: str
    affected_holdings: list[AffectedHolding] = Field(default_factory=list)
    impact_analysis: str = ""
    action_recommendations: list[str] = Field(default_factory=list)
    human_confirm_items: list[HumanConfirmItem] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    agent_votes: list[AgentVoteItem] = Field(default_factory=list)
    consultation_steps: list[ConsultationStep] = Field(default_factory=list)
    status: AlertStatus = "pending"
    resolution: ResolutionRecord | None = None

    @field_validator("symbol")
    @classmethod
    def _clean_symbol(cls, v: str | None) -> str | None:
        return normalize_symbol(v)


# ───────────────────────── 4. 推送记录与回放文件 ─────────────────────────
class PushLog(BaseModel):
    push_id: str
    alert_id: str
    channel: PushChannel
    risk_level: RiskLevel
    sent_at: str
    status: PushStatus
    title: str
    preview_lines: list[str] = Field(default_factory=list)
    error: str | None = None


class ActMeta(BaseModel):
    act: int = Field(ge=1, le=7)
    id: str
    title: str
    start_time: str


class TimelineEntry(BaseModel):
    seq: int
    act: int = Field(ge=1, le=7)
    timestamp: str
    display_clock: str
    kind: TimelineKind
    ref_id: str
    alert_id: str | None = None
    headline: str


class EvaluationMetrics(BaseModel):
    false_positive_rate: float | None = None
    false_negative_rate: float | None = None
    precision: float | None = None
    recall: float | None = None
    citation_valid_rate: float | None = None


class ErrorCase(BaseModel):
    case_id: str
    type: Literal["false_positive", "false_negative"]
    symbol: str
    date: str
    what_happened: str
    root_cause: str = ""
    candidate_rule: str = ""
    rule_status: str = "pending_approval"


class EvaluationReport(BaseModel):
    dataset_name: str = ""
    sample_size: int = 0
    positive_samples: int = 0
    negative_samples: int = 0
    horizon_days: int = 5
    methodology: str = ""
    metrics: EvaluationMetrics = Field(default_factory=EvaluationMetrics)
    error_cases: list[ErrorCase] = Field(default_factory=list)


class ReplayMeta(BaseModel):
    model_config = ConfigDict(extra="allow")

    story_title: str = "CPI 之夜"
    subtitle: str = "面向金融机构的多智能体组合风险监察与可证伪预警"
    event_date: str
    start_time: str
    is_historical_replay: bool = True
    replay_badge: str = "历史事件回放 · 真实系统运行记录"
    exported_at: str
    disclaimer: str = (
        "本页面为真实历史事件的系统运行回放，仅作技术演示，不构成任何投资建议。"
    )


class ReplayBundle(BaseModel):
    schema_version: str = "1.0"
    meta: ReplayMeta
    acts: list[ActMeta] = Field(default_factory=list)
    portfolios: list[Portfolio] = Field(default_factory=list)
    relations: list[RelationEdge] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    alerts: list[RiskAlert] = Field(default_factory=list)
    push_logs: list[PushLog] = Field(default_factory=list)
    timeline: list[TimelineEntry] = Field(default_factory=list)
    evaluation: EvaluationReport | None = None
