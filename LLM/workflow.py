"""Agent workflow: a directed acyclic graph of roles.

An edge (a, b) means b starts after a has finished and is shown a's conclusion. Roles that
do not depend on each other run in parallel.
"""

from __future__ import annotations

from typing import Iterable

from pydantic import BaseModel, Field, model_validator

MAX_NODES = 10
MAX_DEPTH = 5


def remaining_depth(
    nodes: Iterable[str], edges: Iterable[tuple[str, str]]
) -> dict[str, int]:
    """Length of the longest chain starting at each node, itself included.

    Raises ValueError when the graph has a cycle.
    """
    following: dict[str, list[str]] = {n: [] for n in nodes}
    for a, b in edges:
        following[a].append(b)
    depth: dict[str, int] = {}
    visiting: set[str] = set()

    def walk(n: str) -> int:
        if n in visiting:
            raise ValueError("工作流里有循环依赖")
        if n not in depth:
            visiting.add(n)
            depth[n] = 1 + max((walk(m) for m in following[n]), default=0)
            visiting.discard(n)
        return depth[n]

    for n in following:
        walk(n)
    return depth


class Workflow(BaseModel):
    nodes: list[str] = Field(min_length=1, max_length=MAX_NODES)
    edges: list[tuple[str, str]] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def _check(self) -> Workflow:
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("同一个角色在工作流里只能出现一次")
        known = set(self.nodes)
        self.edges = list(dict.fromkeys(self.edges))
        if any(a not in known or b not in known for a, b in self.edges):
            raise ValueError("连线的两端必须是工作流里的角色")
        if max(remaining_depth(self.nodes, self.edges).values()) > MAX_DEPTH:
            raise ValueError(f"最长的一条链不能超过 {MAX_DEPTH} 个角色")
        return self

    def only(self, names: Iterable[str]) -> Workflow | None:
        """The part of the graph made of these roles, or None when nothing is left."""
        keep = set(names)
        nodes = [n for n in self.nodes if n in keep]
        if not nodes:
            return None
        return Workflow(
            nodes=nodes, edges=[e for e in self.edges if keep.issuperset(e)]
        )
