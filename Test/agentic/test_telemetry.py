"""OpenTelemetry：span 树、fingent.* 属性、本地 JSONL 导出。"""

import json

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from LLM import telemetry as tel
from Test.agentic.conftest import SubModel, call, final, scripted, task

ANALYSIS = dict(
    mode="analysis",
    answer="综合偏多。",
    symbol="NVDA",
    final_vote="BUY",
    target_position_pct=0.5,
    confidence=0.7,
    suggestion="分批买入",
)
MULTI = [task("a", "alpha"), task("b", "beta"), task("r", "risk", ["a", "b"])]


def by_id(spans):
    return {s.context.span_id: s for s in spans}


def ancestors(span, index):
    out = []
    while span.parent is not None and span.parent.span_id in index:
        span = index[span.parent.span_id]
        out.append(span.name)
    return out


async def test_span_tree_and_attributes(make_runner):
    runner = make_runner(
        scripted(call("run_task_graph", tasks=MULTI), final(**ANALYSIS)),
        SubModel(votes={"alpha": "BUY", "beta": "BUY", "risk": "HOLD"}),
    )
    await runner.run("英伟达值得买吗", "th-1", user_id="u1")
    spans = runner.exporter.get_finished_spans()
    index = by_id(spans)
    names = [s.name for s in spans]

    # 一次运行 = 一条 trace
    assert len({s.context.trace_id for s in spans}) == 1

    root = next(s for s in spans if s.name == tel.SPAN_RUN)
    assert root.parent is None
    assert root.attributes[tel.ATTR_THREAD_ID] == "th-1"
    assert root.attributes[tel.ATTR_USER_ID] == "u1"
    assert root.attributes[tel.ATTR_ROUTE] == "multi"
    assert root.attributes[tel.ATTR_FINAL_VOTE] == "BUY"
    assert root.attributes[tel.ATTR_REFERENCE_VOTE] == "BUY"
    assert root.resource.attributes[tel.ATTR_ENGINE] == "agentic"
    assert root.resource.attributes["service.name"] == "fingent"

    # 框架自动产生的 GenAI span
    assert "invoke_agent fingent-orchestrator" in names
    assert "execute_tool run_task_graph" in names
    for role in ("alpha", "beta", "risk"):
        assert f"invoke_agent {role}" in names
    assert "execute_tool get_stock_price" in names

    dag = next(s for s in spans if s.name == tel.SPAN_DAG)
    assert dag.attributes[tel.ATTR_DAG_TASK_COUNT] == 3
    assert dag.attributes[tel.ATTR_DAG_LAYER_COUNT] == 2
    assert ancestors(dag, index)[:1] == ["execute_tool run_task_graph"]

    tasks = {
        s.attributes[tel.ATTR_DAG_TASK_ID]: s
        for s in spans
        if s.name == tel.SPAN_DAG_TASK
    }
    assert set(tasks) == {"a", "b", "r"}
    assert tasks["r"].attributes[tel.ATTR_DAG_DEPENDS_ON] == ("a", "b")
    assert tasks["r"].attributes[tel.ATTR_SUBAGENT_ROLE] == "risk"
    assert tasks["a"].attributes[tel.ATTR_VOTE] == "BUY"
    assert tasks["a"].attributes[tel.ATTR_DEGRADED] is False

    # 子 agent 的 span 挂在自己的任务 span 下；依赖任务晚于上游开始
    alpha_run = next(s for s in spans if s.name == "invoke_agent alpha")
    assert ancestors(alpha_run, index)[:3] == [
        tel.SPAN_DAG_TASK,
        tel.SPAN_DAG,
        "execute_tool run_task_graph",
    ]
    assert ancestors(alpha_run, index)[-1] == tel.SPAN_RUN
    assert tasks["r"].start_time >= max(tasks["a"].end_time, tasks["b"].end_time)


async def test_degraded_task_is_flagged_on_span(make_runner):
    runner = make_runner(
        scripted(call("run_task_graph", tasks=[task("a", "alpha")]), final(**ANALYSIS)),
        SubModel(fail={"alpha"}),
    )
    await runner.run("NVDA", "t1")
    span = next(
        s for s in runner.exporter.get_finished_spans() if s.name == tel.SPAN_DAG_TASK
    )
    assert (
        span.attributes[tel.ATTR_DEGRADED] is True
        and span.attributes[tel.ATTR_VOTE] == "HOLD"
    )


def test_jsonl_exporter_writes_one_span_per_line(tmp_path):
    path = tmp_path / "trace.jsonl"
    provider = tel.build_provider("agentic", exporters=[tel.JsonlSpanExporter(path)])
    with tel.fingent_span(
        "outer", provider, **{tel.ATTR_THREAD_ID: "t", "skip": None, "obj": {"k": 1}}
    ):
        with tel.fingent_span(
            "inner", provider, **{tel.ATTR_DAG_DEPENDS_ON: ["a", "b"]}
        ):
            pass

    rows = tel.read_jsonl(path)
    assert [r["name"] for r in rows] == ["inner", "outer"]
    inner, outer = rows
    assert (
        inner["trace_id"] == outer["trace_id"]
        and inner["parent_span_id"] == outer["span_id"]
    )
    assert outer["parent_span_id"] is None
    assert outer["attributes"] == {tel.ATTR_THREAD_ID: "t", "obj": json.dumps({"k": 1})}
    assert inner["attributes"][tel.ATTR_DAG_DEPENDS_ON] == ["a", "b"]
    assert outer["resource"][tel.ATTR_ENGINE] == "agentic"
    assert outer["duration_ms"] >= 0 and outer["status"] == "UNSET"


def test_jsonl_exporter_directory_rolls_by_day(tmp_path):
    provider = tel.build_provider("langgraph", trace_dir=tmp_path / "traces")
    with tel.fingent_span("x", provider):
        pass
    files = list((tmp_path / "traces").glob("*.jsonl"))
    assert len(files) == 1 and len(files[0].stem) == 8
    assert tel.read_jsonl(files[0])[0]["resource"][tel.ATTR_ENGINE] == "langgraph"


def test_setup_can_be_disabled(monkeypatch):
    monkeypatch.setenv("FINGENT_OTEL", "0")
    monkeypatch.setattr(tel, "_provider", None)
    assert tel.setup_telemetry() is None
    with tel.fingent_span("noop") as span:  # 未配置时埋点是 no-op，不报错
        tel.set_attrs(span, **{tel.ATTR_VOTE: "BUY"})


def test_content_capture_can_be_turned_off(monkeypatch):
    assert tel.include_content() is True
    monkeypatch.setenv("FINGENT_OTEL_INCLUDE_CONTENT", "0")
    assert tel.include_content() is False


async def test_include_content_off_keeps_prompts_out_of_spans(make_runner, monkeypatch):
    monkeypatch.setenv("FINGENT_OTEL_INCLUDE_CONTENT", "0")
    exporter = InMemorySpanExporter()
    runner = make_runner(
        scripted(call("run_task_graph", tasks=[task("a", "alpha")]), final(**ANALYSIS)),
        SubModel(votes={"alpha": "BUY"}, reasons={"alpha": "SECRET-REASON"}),
        tracer_provider=tel.build_provider("agentic", exporters=[exporter]),
    )
    await runner.run("SECRET-QUESTION", "t1")
    dumped = json.dumps(
        [dict(s.attributes or {}) for s in exporter.get_finished_spans()],
        default=str,
        ensure_ascii=False,
    )
    assert "SECRET-QUESTION" not in dumped and "SECRET-REASON" not in dumped
