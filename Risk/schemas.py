"""Data contracts of the risk brain. Field names follow 统一数据格式契约_CPI之夜.md (v1.0).

`MarketEvent` (contract §2) goes in, `RiskAlert` (§3) comes out. Fields that are not in the
contract are additions only; they are marked "extension" and consumers may ignore them.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from Data.hk_symbols import resolve_hk
from Data.symbol_alias import alias_symbol
from Sentinel.markets import is_crypto
from Sentinel.schemas import EventType as EventType

RiskLevel = Literal["HIGH", "MEDIUM", "LOW"]
AlertStatus = Literal["pending", "confirmed", "ignored"]
Link = Literal["direct", "indirect"]
ReasonType = Literal[
    "high_risk", "agent_disagreement", "low_confidence", "missing_data"
]
AmlRecommendation = Literal["建议上报", "补充资料", "建议排除"]
NodeType = Literal["macro", "company", "sector", "portfolio"]
RelationType = Literal["impacts", "supplier_of", "belongs_to", "held_by"]
StepType = Literal["tool_call", "finding", "debate", "stress_test", "vote_summary"]

BEIJING = timezone(timedelta(hours=8))


def normalize_symbol(symbol: str) -> str:
    s = (symbol or "").strip()
    if m := re.fullmatch(r"(\d{6})\.(?:SS|SH|SZ|BJ)", s.upper()):
        return m.group(1)  # A-shares are plain six digits here
    return alias_symbol(s) or resolve_hk(s) or s.upper()


def iso(dt: datetime) -> str:
    """Contract timestamp: ISO 8601, Beijing offset, whole seconds."""
    return dt.astimezone(BEIJING).isoformat(timespec="seconds")


class Holding(BaseModel):
    symbol: str = Field(min_length=1)
    weight: float = Field(ge=0, le=1, description="占组合净值比例，0-1")
    name: str = ""
    sector: str = ""

    @field_validator("symbol")
    @classmethod
    def _symbol(cls, v: str) -> str:
        return normalize_symbol(v)


class Portfolio(BaseModel):
    portfolio_id: str = Field(min_length=1)
    name: str = ""
    category: str = ""
    aum_usd: Optional[float] = None
    max_single_weight: Optional[float] = Field(default=None, gt=0, le=1)
    max_sector_weight: Optional[float] = Field(default=None, gt=0, le=1)
    holdings: list[Holding] = Field(default_factory=list)


class RelationEdge(BaseModel):
    edge_id: str = ""
    source_id: str
    source_type: NodeType = "company"
    source_label: str = ""
    target_id: str
    target_type: NodeType = "company"
    target_label: str = ""
    relation_type: RelationType
    relation_label: str = ""
    strength: str = ""
    evidence_source: str = ""
    source_url: str = ""

    @model_validator(mode="after")
    def _normalize(self) -> "RelationEdge":
        if self.source_type == "company":
            self.source_id = normalize_symbol(self.source_id)
        if self.target_type == "company":
            self.target_id = normalize_symbol(self.target_id)
        return self


class RawData(BaseModel):
    """Detector numbers. Unknown keys are kept, all are optional for external events."""

    model_config = ConfigDict(extra="allow")

    trading_day: Optional[date] = None
    return_1d: Optional[float] = None
    sigma_multiple: Optional[float] = None
    vol_ratio: Optional[float] = None
    daily_vol20_prev: Optional[float] = None  # daily, not annualised
    triggers: list[str] = Field(default_factory=list)


class MarketEvent(BaseModel):
    """契约 §2 的 Event。外部测试案例可以只给 event_id 和 summary / text。"""

    event_id: str = Field(min_length=1)
    event_type: EventType = "news_event"
    symbol: Optional[str] = None
    related_symbols: list[str] = Field(default_factory=list)
    title: str = ""
    summary: str = ""
    occurred_at: Optional[datetime] = None
    detected_at: Optional[datetime] = None
    source_name: str = ""
    source_url: str = ""
    raw_data: RawData = Field(default_factory=RawData)
    text: str = Field(default="", description="extension：公告 / 外部案例原文")
    background: dict[str, str] = Field(
        default_factory=dict,
        description="extension：系统里与此事相关的其他记录，按数据源分组，见 Risk/materials.py",
    )

    @field_validator("symbol")
    @classmethod
    def _symbol(cls, v: Optional[str]) -> Optional[str]:
        return normalize_symbol(v) or None if v else None

    @field_validator("related_symbols")
    @classmethod
    def _symbols(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(s for s in map(normalize_symbol, v) if s))

    @field_validator("occurred_at", "detected_at")
    @classmethod
    def _aware(cls, v: Optional[datetime]) -> Optional[datetime]:
        return v.replace(tzinfo=BEIJING) if v and v.tzinfo is None else v

    def day(self) -> Optional[date]:
        """Trading day the event belongs to, in the time zone of its market."""
        if self.raw_data.trading_day:
            return self.raw_data.trading_day
        if self.occurred_at is None:
            return None
        s = self.symbol or ""
        if self.event_type == "crypto_event" or is_crypto(s):
            return self.occurred_at.astimezone(timezone.utc).date()
        asia = s.endswith(".HK") or s.isdigit() or s in {"^HSI", "^HSCE"}
        zone = BEIJING if asia else ZoneInfo("America/New_York")
        return self.occurred_at.astimezone(zone).date()

    @classmethod
    def from_text(cls, text: str, now: datetime) -> "MarketEvent":
        """Plain-text external case. The id depends on the text only, so reruns agree."""
        import hashlib

        digest = hashlib.sha256(text.strip().encode()).hexdigest()[:8]
        return cls(
            event_id=f"evt_{now.astimezone(BEIJING):%Y%m%d}_EXTERNAL_{digest}",
            title=text.strip().splitlines()[0][:60] if text.strip() else "",
            text=text,
            detected_at=now,
        )


class AffectedHolding(BaseModel):
    portfolio_id: str
    portfolio_name: str = ""
    symbol: str
    relation: Link
    weight: float
    transmission_path: list[str]
    impact_note: str
    source_url: str = ""  # extension: source of the relation edge used


class ConfirmItem(BaseModel):
    id: str = ""
    reason_type: ReasonType
    text: str
    checked: bool = False
    code: str = ""  # extension: exact rule that asked


class Evidence(BaseModel):
    id: str
    title: str = ""
    source_type: str
    url: str = ""
    published_at: Optional[str] = None
    excerpt: str = ""


class AgentVote(BaseModel):
    agent: str
    agent_label: str
    vote: str
    risk_level: RiskLevel
    target_position_pct: float
    confidence: float
    summary: str
    evidence_ids: list[str] = Field(default_factory=list)
    degraded: bool = False  # extension: failed or unparsable, the vote is a placeholder


class ConsultationStep(BaseModel):
    step_id: str
    timestamp: str
    agent: str
    agent_label: str
    step_type: StepType
    title: str
    tool_name: Optional[str] = None
    detail: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class Resolution(BaseModel):
    action: Literal["confirmed", "ignored"]
    operator: str = ""
    checked_item_ids: list[str] = Field(default_factory=list)
    note: str = ""
    resolved_at: Optional[datetime] = None


class Cause(BaseModel):
    """异动归因的一条结论。supported=False 表示证据无法核对。"""

    claim: str
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0, le=1)
    supported: bool = False


class StressImpact(BaseModel):
    symbol: str
    weight: float
    beta: float
    impact_pct: float


class StressResult(BaseModel):
    """一个组合在一个情景下的估算影响。not_counted 是无法估算、没有计入的持仓。"""

    portfolio_id: str
    portfolio_name: str = ""
    kind: Literal["stock", "market"]
    scenario: str
    shock_pct: float
    portfolio_impact_pct: float
    impacts: list[StressImpact] = Field(default_factory=list)
    not_counted: list[str] = Field(default_factory=list)


class Debate(BaseModel):
    """多空辩论。bull = 风险被高估，bear = 风险被低估。不改变投票。"""

    bull: str
    bear: str
    bull_reply: str = ""
    bear_reply: str = ""
    stronger: Literal["bull", "bear", "even"] = "even"
    summary: str = ""
    unresolved: list[str] = Field(default_factory=list)


class AmlReason(BaseModel):
    text: str
    tx_ids: list[str] = Field(min_length=1)


class AmlOpinion(BaseModel):
    """One role on a suspicious-transaction case. `recommendation` is None when it failed."""

    agent: str
    agent_label: str
    recommendation: Optional[AmlRecommendation] = None
    summary: str = ""
    reasons: list[AmlReason] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    rejected_tx_ids: list[str] = Field(default_factory=list)
    error: str = ""


class AmlPanel(BaseModel):
    recommendation: AmlRecommendation
    summary: str
    reasons: list[AmlReason]
    missing: list[str] = Field(default_factory=list)
    opinions: list[AmlOpinion]
    rule_level: str = ""


class RiskAlert(BaseModel):
    """契约 §3 的 RiskAlert。"""

    alert_id: str
    event_id: str
    symbol: Optional[str]
    title: str
    risk_level: RiskLevel
    confidence: float
    created_at: str
    affected_holdings: list[AffectedHolding] = Field(default_factory=list)
    impact_analysis: str = ""
    action_recommendations: list[str] = Field(default_factory=list)
    human_confirm_items: list[ConfirmItem] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    agent_votes: list[AgentVote] = Field(default_factory=list)
    consultation_steps: list[ConsultationStep] = Field(default_factory=list)
    status: AlertStatus = "pending"
    resolution: Optional[Resolution] = None
    # Extensions
    risk_score: int = 0
    risk_drivers: list[str] = Field(default_factory=list)
    causes: list[Cause] = Field(default_factory=list)
    stress_tests: list[StressResult] = Field(default_factory=list)
    debate: Optional[Debate] = None
    aml_panel: Optional[AmlPanel] = None
    rule_version: str = ""
    final_vote: str = ""  # lets the grade be worked out again with other rules
