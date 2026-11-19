"""agentic 版的数据契约：子 agent 的结构化投票、任务图、最终报告。"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

Vote = Literal["STRONG_BUY", "BUY", "HOLD", "REDUCE", "SELL", "STRONG_SELL"]
VALID_VOTES = {"STRONG_BUY", "BUY", "HOLD", "REDUCE", "SELL", "STRONG_SELL"}
UNKNOWN_STOCK = "未知股票"


class AgentVote(BaseModel):
    """子 agent 的结构化结论（取代 LangGraph 版里对 JSON 文本的兜底解析）。"""

    symbol: str = Field(description="分析的股票代码或名称")
    vote: Vote = Field(description="投票方向")
    target_position_pct: float = Field(ge=0, le=1, description="建议仓位，0-1")
    confidence: float = Field(ge=0, le=1, description="置信度，0-1")
    reason: str = Field(
        description="分析理由（面向用户的完整说明，引用证据时保留 [E12] 这类编号）"
    )
    portfolio_suggestion: str = Field(
        default="", description="组合层面的补充建议，可为空"
    )


class TaskSpec(BaseModel):
    """任务图里的一个节点：把一件自包含的事交给一个角色。"""

    id: str = Field(description="任务 id，图内唯一，如 t1 / fundamentals")
    agent: str = Field(description="执行该任务的子 agent 角色名")
    task: str = Field(description="自包含的任务说明（子 agent 看不到主对话）")
    symbol: Optional[str] = Field(
        default=None, description="该任务分析的股票代码或名称"
    )
    depends_on: List[str] = Field(
        default_factory=list, description="必须先完成的上游任务 id；其报告会传给本任务"
    )

    @field_validator("id", "agent")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = (v or "").strip()
        if not v:
            raise ValueError("不能为空")
        return v


class FinalReport(BaseModel):
    """主 agent 的最终输出。"""

    mode: Literal["chat", "sector", "clarify", "analysis"] = Field(
        description="chat=闲聊/通用问题; sector=板块或大盘问题(未指定个股); "
        "clarify=信息不足需要用户补充; analysis=已派发子 agent 完成个股分析"
    )
    answer: str = Field(
        description="给用户的回复：闲聊回复 / 澄清问题 / 汇总各子 agent 报告后的综合分析"
    )
    symbol: Optional[str] = Field(default=None, description="analysis 模式下的股票")
    final_vote: Optional[Vote] = Field(
        default=None, description="analysis 模式下的最终决策"
    )
    target_position_pct: Optional[float] = Field(default=None, ge=0, le=1)
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    suggestion: str = Field(default="", description="一句话操作建议")


def hold_fallback(
    stock: str, agent_name: str, reason: str, error: bool = True
) -> Dict[str, Any]:
    """子 agent 失败时的兜底结果（与 LangGraph 版口径一致：观望 + error 标记）。"""
    return {
        "symbol": stock,
        "vote": "HOLD",
        "target_position_pct": 0.3,
        "confidence": 0.3,
        "reason": reason,
        "portfolio_suggestion": "",
        "error": error,
        "tool_chain": [],
        "raw_output": "",
        "agent_name": agent_name,
    }
