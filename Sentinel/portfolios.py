"""机构样例组合加载与直接/间接持仓关联映射。"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Literal

import yaml

from Sentinel.schemas import (
    AffectedHolding,
    Event,
    Portfolio,
    PortfolioHolding,
    RelationEdge,
    normalize_symbol,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIOS_PATH = PROJECT_ROOT / "config" / "portfolios.yaml"
DEFAULT_HK_PORTFOLIOS_PATH = PROJECT_ROOT / "config" / "portfolios_hk.yaml"
DEFAULT_RELATIONS_PATH = PROJECT_ROOT / "config" / "relations.yaml"
DEFAULT_HK_RELATIONS_PATH = PROJECT_ROOT / "config" / "relations_hk.yaml"

PortfolioPreset = Literal["us", "hk", "all"]


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_portfolios(path: Path = Path("config/portfolios.yaml")) -> list[Portfolio]:
    """从 YAML 加载机构样例组合配置。"""
    resolved = _resolve_path(path)
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    items = raw.get("portfolios") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"组合配置格式错误（期望 portfolios 列表）: {resolved}")
    return [Portfolio.model_validate(item) for item in items]


def followed(user_id: str, for_risk: bool = True) -> tuple[list[Portfolio], bool]:
    """What this account follows, watched stocks with weight 0, and whether it is its own.
    For the risk centre, only the stocks the person wants it to check.
    An account that has not added anything yet has no portfolio, or the sample ones when it
    shows demo data."""
    from Data.accounts import get_accounts, weights_of
    from Sentinel.mine import MineStore

    try:
        rows = get_accounts().holdings(user_id)
    except Exception:
        if user_id:
            raise
        rows = []  # without accounts the database of accounts may not exist
    prefer = MineStore(user_id).preferences()
    if not rows:
        return (load_portfolios() if prefer.demo_data else []), False
    weights = weights_of(rows)  # of everything, also when some are left out below
    if for_risk:
        rows = [r for r in rows if r["symbol"] not in prefer.risk_skip]
    mine = Portfolio(
        portfolio_id="mine",
        name="我的持仓",
        category="",
        # No limits: the sample limits are rules for institutions.
        max_single_weight=1.0,
        max_sector_weight=1.0,
        holdings=[
            PortfolioHolding(
                symbol=r["symbol"], name=r["name"], weight=weights[r["symbol"]]
            )
            for r in rows
        ],
    )
    return [mine], True


def load_relations(path: Path) -> list[RelationEdge]:
    """从 JSON 或 YAML 加载 4 号整理的实体关系图谱。"""
    resolved = _resolve_path(path)
    text = resolved.read_text(encoding="utf-8")
    raw = (
        json.loads(text) if resolved.suffix.lower() == ".json" else yaml.safe_load(text)
    )
    items = raw.get("relations") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError(f"关系图谱格式错误（期望 relations 列表）: {resolved}")
    return [RelationEdge.model_validate(item) for item in items]


def load_portfolio_preset(preset: PortfolioPreset = "us") -> list[Portfolio]:
    """按市场预设加载样例机构组合（默认 us 保持 CPI 之夜离线评测兼容性不变）。"""
    if preset == "us":
        return load_portfolios(DEFAULT_PORTFOLIOS_PATH)
    if preset == "hk":
        return load_portfolios(DEFAULT_HK_PORTFOLIOS_PATH)
    if preset == "all":
        return [
            *load_portfolios(DEFAULT_PORTFOLIOS_PATH),
            *load_portfolios(DEFAULT_HK_PORTFOLIOS_PATH),
        ]
    raise ValueError(f"不支持的组合预设: {preset}")


def load_relations_preset(preset: PortfolioPreset = "us") -> list[RelationEdge]:
    """按市场预设加载实体关系图谱（支持美股、港股跨境或合并全量图谱）。"""
    if preset == "us":
        return load_relations(DEFAULT_RELATIONS_PATH)
    if preset == "hk":
        return load_relations(DEFAULT_HK_RELATIONS_PATH)
    if preset == "all":
        seen: set[str] = set()
        merged: list[RelationEdge] = []
        for edge in [
            *load_relations(DEFAULT_RELATIONS_PATH),
            *load_relations(DEFAULT_HK_RELATIONS_PATH),
        ]:
            if edge.edge_id not in seen:
                seen.add(edge.edge_id)
                merged.append(edge)
        return merged
    raise ValueError(f"不支持的关系图谱预设: {preset}")


def universe_symbols(portfolios: list[Portfolio]) -> list[str]:
    """汇总全部组合里的去重股票代码（保持配置顺序）。"""
    seen: set[str] = set()
    out: list[str] = []
    for pf in portfolios:
        for h in pf.holdings:
            if h.symbol not in seen:
                seen.add(h.symbol)
                out.append(h.symbol)
    return out


def supplier_watchlist(
    holdings: list[str], relations: list[RelationEdge], max_hops: int = 2
) -> list[str]:
    """保留持仓顺序，沿 supplier_of 从客户逐层向上游扩展监测范围。"""
    watched = dict.fromkeys(s for code in holdings if (s := normalize_symbol(code)))
    for _ in range(max_hops):
        # 先收集一整层再更新，避免边的排列顺序影响跳数。
        upstream = [
            supplier
            for edge in relations
            if edge.relation_type == "supplier_of"
            and normalize_symbol(edge.target_id) in watched
            and (supplier := normalize_symbol(edge.source_id))
            and supplier not in watched
        ]
        if not upstream:
            break
        watched.update(dict.fromkeys(upstream))
    return list(watched)


def match_affected_holdings(
    event: Event,
    portfolios: list[Portfolio],
    relations: list[RelationEdge] | None = None,
    max_hops: int = 2,
) -> list[AffectedHolding]:
    """根据事件与关系图谱，找出全部直接持仓及供应链/行业间接风险敞口。

    查找逻辑：
    1. 直接关联：组合持有 event.symbol，新闻和无主代码事件还匹配 event.related_symbols；
    2. 间接关联：从事件起点节点沿 relations 双向（supplier_of / impacts）做最多 max_hops 跳广度搜索，
       命中的其它持仓标的一律标记 relation='indirect' 并保留传导路径 transmission_path。
    """
    relations = relations or []
    direct_seeds: list[str] = []
    if event.symbol:
        direct_seeds.append(event.symbol)
    if not event.symbol or event.event_type == "news_event":
        direct_seeds.extend(s for s in event.related_symbols if s not in direct_seeds)
    direct_set = set(direct_seeds)

    # 1. 先记录全部直接持仓
    affected: list[AffectedHolding] = []
    seen_pairs: set[tuple[str, str]] = set()
    for pf in portfolios:
        for h in pf.holdings:
            if h.symbol in direct_set:
                seen_pairs.add((pf.portfolio_id, h.symbol))
                path = [h.symbol, pf.portfolio_id]
                affected.append(
                    AffectedHolding(
                        portfolio_id=pf.portfolio_id,
                        portfolio_name=pf.name,
                        symbol=h.symbol,
                        relation="direct",
                        weight=h.weight,
                        transmission_path=path,
                        impact_note=f"直接持仓（权重 {h.weight * 100:.1f}%），命中事件 {event.title or event.event_id}",
                    )
                )

    if not relations or max_hops <= 0:
        return affected

    # 2. 沿关系图谱传播（supplier_of 双向可传导上下游风险，impacts 正向传导）
    adjacency: dict[str, list[tuple[str, str]]] = {}
    for edge in relations:
        src = normalize_symbol(edge.source_id) or edge.source_id
        dst = normalize_symbol(edge.target_id) or edge.target_id
        adjacency.setdefault(src, []).append((dst, edge.relation_label))
        if edge.relation_type == "supplier_of":
            adjacency.setdefault(dst, []).append(
                (src, f"供应链联动（{edge.relation_label}）")
            )

    # 起点包括直接标的 + 宏观节点（如果 raw_data 或 event_id 标识了宏观代码）
    bfs_roots = list(direct_seeds)
    macro_node = event.raw_data.get("macro_node_id")
    if isinstance(macro_node, str) and macro_node.strip():
        bfs_roots.append(macro_node.strip().upper())

    discovered_paths: dict[str, tuple[list[str], str]] = {}
    queue: deque[tuple[str, list[str], int]] = deque(
        (root, [root], 0) for root in bfs_roots
    )
    visited = set(bfs_roots)

    while queue:
        node, path, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for nxt, label in adjacency.get(node, []):
            if nxt in visited:
                continue
            visited.add(nxt)
            next_path = [*path, nxt]
            if nxt not in direct_set:
                discovered_paths[nxt] = (next_path, label)
            queue.append((nxt, next_path, depth + 1))

    for pf in portfolios:
        for h in pf.holdings:
            if (pf.portfolio_id, h.symbol) in seen_pairs:
                continue
            hit = discovered_paths.get(h.symbol)
            if hit is None:
                continue
            path, label = hit
            seen_pairs.add((pf.portfolio_id, h.symbol))
            affected.append(
                AffectedHolding(
                    portfolio_id=pf.portfolio_id,
                    portfolio_name=pf.name,
                    symbol=h.symbol,
                    relation="indirect",
                    weight=h.weight,
                    transmission_path=[*path, pf.portfolio_id],
                    impact_note=f"间接风险（{label}，权重 {h.weight * 100:.1f}%）",
                )
            )

    return affected
