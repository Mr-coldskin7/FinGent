"""Agent workflow: a directed acyclic graph of roles.

An edge (a, b) means b starts after a has finished and is shown a's conclusion. Roles that
do not depend on each other run in parallel.

A data source is no role: it does not run and does not vote. An input (source, role) shows
the records of that source to the role. Without `inputs` every role sees every source.
"""

from __future__ import annotations

from typing import Iterable, Literal, cast, get_args

from pydantic import BaseModel, Field, model_validator

MAX_NODES = 10
MAX_DEPTH = 5

SourceKind = Literal[
    "alert", "relation", "financials", "transaction", "payment", "feed", "note"
]
SOURCE_PREFIX = "source:"  # marks a data source among the nodes of a canvas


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
    inputs: list[tuple[SourceKind, str]] | None = Field(default=None, max_length=100)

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
        if self.inputs is not None:
            self.inputs = list(dict.fromkeys(self.inputs))
            if any(role not in known for _, role in self.inputs):
                raise ValueError("数据源只能连到工作流里的角色")
        return self

    @classmethod
    def from_canvas(cls, ids: list[str], edges: list[tuple[str, str]]) -> Workflow:
        """Split the nodes of a canvas into roles and data sources."""
        sources = [i for i in ids if i.startswith(SOURCE_PREFIX)]
        if len(set(sources)) != len(sources):
            raise ValueError("同一个数据源在工作流里只能出现一次")
        kinds = {s: s.removeprefix(SOURCE_PREFIX) for s in sources}
        if set(kinds.values()) - set(get_args(SourceKind)):
            raise ValueError("没有这个数据源")
        if any(b in kinds for _, b in edges):
            raise ValueError("数据源只能作为起点")
        roles = [i for i in ids if i not in kinds]
        if not roles:
            raise ValueError("工作流里至少要有一个角色")
        return cls(
            nodes=roles,
            edges=[e for e in edges if e[0] not in kinds],
            inputs=[(cast(SourceKind, kinds[a]), b) for a, b in edges if a in kinds]
            if sources
            else None,
        )

    def sources_of(self, role: str) -> list[str] | None:
        """None means all of them."""
        if self.inputs is None:
            return None
        return [kind for kind, r in self.inputs if r == role]

    def only(self, names: Iterable[str]) -> Workflow | None:
        """The part of the graph made of these roles, or None when nothing is left."""
        keep = set(names)
        nodes = [n for n in self.nodes if n in keep]
        if not nodes:
            return None
        return Workflow(
            nodes=nodes,
            edges=[e for e in self.edges if keep.issuperset(e)],
            inputs=None
            if self.inputs is None
            else [i for i in self.inputs if i[1] in keep],
        )
