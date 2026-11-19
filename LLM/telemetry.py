"""统一可观测性入口（OpenTelemetry）— 与编排框架无关。

约定（agentic 版已接入；LangGraph 版之后复用同一套）：
- LLM / 工具 / agent 运行：沿用 OpenTelemetry GenAI 语义约定（`gen_ai.*`），
  Pydantic AI 的 `invoke_agent <name>` / `execute_tool <name>` span 由框架自动产生；
- FinGent 业务维度：统一用 `fingent.*` 属性（见下方常量），业务 span 用 `fingent_span()` 创建；
- 落盘：默认把结束的 span 逐行写入 `Eval/traces/<YYYYMMDD>.jsonl`（无需起 collector）；
  设置了 `OTEL_EXPORTER_OTLP_ENDPOINT` 时同时走 OTLP/HTTP 导出到任意后端。

环境变量：
  FINGENT_OTEL=0                    关闭（不安装任何导出器）
  FINGENT_OTEL_TRACE_DIR=<dir>      JSONL 目录（默认 Eval/traces）
  FINGENT_OTEL_INCLUDE_CONTENT=0    span 里不记录 prompt / 工具参数 / 返回内容
  OTEL_EXPORTER_OTLP_ENDPOINT=...   追加 OTLP 导出
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional, Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

SERVICE_NAME = "fingent"
TRACER_NAME = "fingent"
DEFAULT_TRACE_DIR = Path(__file__).resolve().parent.parent / "Eval" / "traces"

# ── fingent.* 属性名（两种引擎共用，改名请同步 docs/AGENTIC.md）──
ATTR_ENGINE = "fingent.engine"  # langgraph | agentic
ATTR_THREAD_ID = "fingent.thread_id"
ATTR_USER_ID = "fingent.user_id"
ATTR_ROUTE = "fingent.route"  # chat | sector | clarify | single | multi
ATTR_SYMBOL = "fingent.symbol"
ATTR_VOTE = "fingent.vote"
ATTR_FINAL_VOTE = "fingent.final_vote"
ATTR_REFERENCE_VOTE = "fingent.reference_vote"
ATTR_DEGRADED = "fingent.degraded"
ATTR_SUBAGENT_ROLE = "fingent.subagent.role"
ATTR_DAG_TASK_ID = "fingent.dag.task_id"
ATTR_DAG_DEPENDS_ON = "fingent.dag.depends_on"
ATTR_DAG_TASK_COUNT = "fingent.dag.task_count"
ATTR_DAG_LAYER_COUNT = "fingent.dag.layer_count"

# ── span 名 ──
SPAN_RUN = "fingent.run"
SPAN_DAG = "fingent.dag"
SPAN_DAG_TASK = "fingent.dag.task"

_lock = threading.Lock()
_provider: Optional[TracerProvider] = None


def _ns_to_iso(ns: Optional[int]) -> Optional[str]:
    if not ns:
        return None
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()


def span_to_dict(span: ReadableSpan) -> dict:
    """ReadableSpan → 可 JSON 序列化的扁平字典（JSONL 一行）。"""
    ctx = span.get_span_context()
    parent = span.parent
    return {
        "trace_id": f"{ctx.trace_id:032x}" if ctx else None,
        "span_id": f"{ctx.span_id:016x}" if ctx else None,
        "parent_span_id": f"{parent.span_id:016x}" if parent else None,
        "name": span.name,
        "start": _ns_to_iso(span.start_time),
        "end": _ns_to_iso(span.end_time),
        "duration_ms": (
            round((span.end_time - span.start_time) / 1e6, 3)
            if span.start_time and span.end_time
            else None
        ),
        "status": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
        "resource": dict(span.resource.attributes or {}),
    }


class JsonlSpanExporter(SpanExporter):
    """把 span 逐行追加到本地 JSONL。path 是目录时按天滚动（<YYYYMMDD>.jsonl）。"""

    def __init__(self, path: Path | str):
        self._path = Path(path)
        self._write_lock = threading.Lock()

    def _target(self) -> Path:
        if self._path.suffix == ".jsonl":
            self._path.parent.mkdir(parents=True, exist_ok=True)
            return self._path
        self._path.mkdir(parents=True, exist_ok=True)
        return self._path / f"{datetime.now():%Y%m%d}.jsonl"

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            lines = [
                json.dumps(span_to_dict(s), ensure_ascii=False, default=str)
                for s in spans
            ]
            with self._write_lock, self._target().open("a", encoding="utf-8") as fp:
                fp.write("\n".join(lines) + "\n")
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:  # 无常驻资源
        return None


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def build_provider(
    engine: str = "agentic",
    exporters: Optional[Sequence[SpanExporter]] = None,
    trace_dir: Optional[Path | str] = None,
) -> TracerProvider:
    """构造一个独立的 TracerProvider（不触碰全局状态，测试直接用它）。

    exporters 显式传入时只用传入的（同步导出，便于断言）；否则按环境变量装配
    JSONL（+ 可选 OTLP）。
    """
    provider = TracerProvider(
        resource=Resource.create({"service.name": SERVICE_NAME, ATTR_ENGINE: engine})
    )
    if exporters is not None:
        for exp in exporters:
            provider.add_span_processor(SimpleSpanProcessor(exp))
        return provider

    target = trace_dir or os.getenv("FINGENT_OTEL_TRACE_DIR") or DEFAULT_TRACE_DIR
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(target)))
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider


def setup_telemetry(engine: str = "agentic") -> Optional[TracerProvider]:
    """进程级幂等初始化；FINGENT_OTEL=0 时返回 None（所有埋点变为 no-op）。"""
    global _provider
    if not _env_flag("FINGENT_OTEL", True):
        return None
    with _lock:
        if _provider is None:
            _provider = build_provider(engine)
        return _provider


def include_content() -> bool:
    return _env_flag("FINGENT_OTEL_INCLUDE_CONTENT", True)


def get_tracer(provider: Optional[TracerProvider] = None) -> trace.Tracer:
    """有 provider 用 provider；否则用全局（未配置时为 no-op tracer）。"""
    if provider is not None:
        return provider.get_tracer(TRACER_NAME)
    return trace.get_tracer(TRACER_NAME)


def _clean_attrs(attrs: dict) -> dict:
    """OTel 属性只接受 str/bool/int/float 及其同构序列；None 丢弃，其余转字符串。"""
    out: dict = {}
    for k, v in attrs.items():
        if v is None:
            continue
        if isinstance(v, (str, bool, int, float)):
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(i, str) for i in v):
            out[k] = list(v)
        else:
            out[k] = json.dumps(v, ensure_ascii=False, default=str)
    return out


@contextmanager
def fingent_span(
    name: str,
    provider: Optional[TracerProvider] = None,
    **attributes: Any,
) -> Generator[trace.Span, None, None]:
    """创建一个业务 span 并设为当前 span（子 agent / 工具 span 会自动挂在它下面）。"""
    tracer = get_tracer(provider)
    with tracer.start_as_current_span(
        name, attributes=_clean_attrs(attributes)
    ) as span:
        yield span


def set_attrs(span: trace.Span, **attributes: Any) -> None:
    for k, v in _clean_attrs(attributes).items():
        span.set_attribute(k, v)


def read_jsonl(path: Path | str) -> list[dict]:
    """读取 JSONL trace（评测/对比脚本用）。"""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows
