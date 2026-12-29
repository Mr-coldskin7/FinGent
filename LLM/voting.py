"""加权投票（纯函数）— LangGraph 版 `_voting` 与 agentic 版 reference_vote 共用。

从 LLM/graph.py::_voting 原样抽出，不依赖任何编排框架，便于单测与两种引擎对比。
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

# Single-name cap shared by every role and both engines (risk-manager's limit).
MAX_SINGLE_POSITION = 0.30

BUY_VOTES = ("BUY", "STRONG_BUY")
SELL_VOTES = ("SELL", "STRONG_SELL")


def vote_thresholds(config: Any = None) -> Dict[str, float]:
    """从 Settings 读取阈值；无配置时用默认值。"""
    return {
        "strong_th": getattr(config, "vote_strong_threshold", 0.75) if config else 0.75,
        "majority_th": getattr(config, "vote_majority_threshold", 0.4)
        if config
        else 0.4,
        "reduce_th": getattr(config, "vote_reduce_threshold", 0.4) if config else 0.4,
    }


def weighted_vote(
    agent_results: Mapping[str, Mapping[str, Any]],
    weights: Optional[Mapping[str, float]] = None,
    strong_th: float = 0.75,
    majority_th: float = 0.4,
    reduce_th: float = 0.4,
) -> Dict[str, Any]:
    """对各 agent 的投票做加权汇总。

    返回 final_vote / confidence(0-100 整数) / suggestion / target_pct，
    以及归一化后的各方向权重（便于解释与对比）。
    """
    weights = weights or {}
    weighted_buy = weighted_sell = weighted_reduce = weighted_hold = 0.0
    weighted_target_pct = 0.0
    total_weight = 0.0

    for name, r in agent_results.items():
        w = weights.get(name, 1.0)
        vote = r.get("vote", "HOLD")
        pct = r.get("target_position_pct", 0.5)
        if vote in BUY_VOTES:
            weighted_buy += w
        elif vote in SELL_VOTES:
            weighted_sell += w
        elif vote == "REDUCE":
            weighted_reduce += w
        else:
            weighted_hold += w
        weighted_target_pct += pct * w
        total_weight += w

    norm_buy = weighted_buy / total_weight if total_weight else 0
    norm_sell = weighted_sell / total_weight if total_weight else 0
    norm_reduce = weighted_reduce / total_weight if total_weight else 0
    norm_hold = weighted_hold / total_weight if total_weight else 0
    avg_target_pct = weighted_target_pct / total_weight if total_weight else 0.4

    if norm_buy >= strong_th:
        final_vote, confidence, suggestion = (
            "STRONG_BUY",
            int(70 + norm_buy * 30),
            "多数意见看多，可在限额内评估增持并复核仓位敞口",
        )
        target_pct = min(0.8, avg_target_pct * 1.2)
    elif norm_buy > majority_th and norm_sell == 0 and norm_reduce == 0:
        final_vote, confidence, suggestion = (
            "BUY",
            int(50 + norm_buy * 40),
            "意见偏多，可小幅增持，需先复核仓位限额",
        )
        target_pct = avg_target_pct * 0.8
    elif norm_sell >= strong_th:
        final_vote, confidence, suggestion = (
            "STRONG_SELL",
            int(70 + norm_sell * 30),
            "多数意见看空，建议启动减持评估并提交人工确认",
        )
        target_pct = 0.0
    elif norm_sell > majority_th and norm_buy == 0:
        final_vote, confidence, suggestion = (
            "SELL",
            int(50 + norm_sell * 40),
            "意见偏空，建议降低敞口并持续监察",
        )
        target_pct = 0.1
    elif norm_reduce > reduce_th and norm_buy == 0 and norm_sell == 0:
        final_vote, confidence, suggestion = (
            "REDUCE",
            int(40 + norm_reduce * 40),
            "风险指标提示降低敞口，建议复核仓位",
        )
        target_pct = avg_target_pct * 0.5
    else:
        final_vote, confidence, suggestion = (
            "HOLD",
            int(30 + max(norm_buy, norm_sell, norm_hold) * 40),
            "意见分歧或信号不足，维持现有敞口并继续观察",
        )
        target_pct = avg_target_pct

    target_pct = min(target_pct, MAX_SINGLE_POSITION)

    return {
        "final_vote": final_vote,
        "confidence": confidence,
        "suggestion": suggestion,
        "target_pct": target_pct,
        "norm": {
            "buy": norm_buy,
            "sell": norm_sell,
            "reduce": norm_reduce,
            "hold": norm_hold,
        },
    }
