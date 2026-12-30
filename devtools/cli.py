"""FinGent 功能测试 CLI：给 agent / 脚本用的确定性入口，所有输出都是 JSON。

默认走 fake 模式（真实 api_server + 脚本化模型 + 固定数据，不联网、不花钱、结果确定）；
加 --live 则走真实后端（真实 LLM 与数据源）。请求在进程内通过 FastAPI TestClient 发出，
不需要先启动服务。

    uv run python -m devtools.cli scenarios                       # fake 场景关键字
    uv run python -m devtools.cli chat "英伟达值得买吗"            # 一次对话（结果 JSON）
    uv run python -m devtools.cli chat "英伟达 减仓" --stream      # 同时输出 SSE 进度事件
    uv run python -m devtools.cli chat "苹果" --agents morefit     # 显式指定角色
    uv run python -m devtools.cli api GET /api/v1/agents           # 任意接口
    uv run python -m devtools.cli api POST /api/v1/backtest-stream --json '{"symbol":"NVDA"}'
    uv run python -m devtools.cli vote < votes.json                # 加权投票纯函数
    uv run python -m devtools.cli check                            # 内置功能检查（失败时退出码 1）
    uv run python -m devtools.cli serve --port 8000                # 启动 fake 后端（给前端 / bombadil）

退出码：0 成功；1 检查失败或请求返回 success=false；2 参数错误。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

_CLIENT: Dict[bool, Any] = {}


def _emit(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")


@contextlib.contextmanager
def _quiet():
    """业务代码会往 stdout 打印进度；CLI 的 stdout 只留 JSON，进度转到 stderr。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield
    sys.stderr.write(buf.getvalue())


def client(live: bool = False):
    """进程内的 TestClient（以本机回环地址访问，与真实部署的本机访问规则一致）。"""
    if live not in _CLIENT:
        with _quiet():
            if not live:
                from devtools.fake import prepare_env

                prepare_env()  # must run before api_server is imported
            # Whoever runs this already has the machine; there is no account to log in to.
            os.environ["FINGENT_REQUIRE_LOGIN"] = "false"
            import api_server

            if not live:
                from devtools.fake import enable

                enable(api_server)
            from fastapi.testclient import TestClient

            _CLIENT[live] = TestClient(api_server.app, client=("127.0.0.1", 50000))
    return _CLIENT[live]


def parse_sse(text: str) -> List[Dict[str, Any]]:
    """SSE 文本 → [{event, data}]；data 是 JSON 时解析成对象。"""
    events, cur = [], {}
    for line in text.splitlines():
        line = line.rstrip("\r")
        if not line:
            if cur:
                events.append(cur)
                cur = {}
            continue
        key, _, val = line.partition(":")
        val = val[1:] if val.startswith(" ") else val
        if key == "event":
            cur["event"] = val
        elif key == "data":
            try:
                cur["data"] = json.loads(val)
            except ValueError:
                cur["data"] = val
    if cur:
        events.append(cur)
    return [e for e in events if e.get("event") != "ping"]


def request(
    method: str, path: str, body: Optional[dict] = None, live: bool = False
) -> Tuple[int, Any]:
    c = client(live)
    with _quiet():
        r = c.request(method.upper(), path, json=body)
    if "text/event-stream" in r.headers.get("content-type", ""):
        return r.status_code, parse_sse(r.text)
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, r.text


def chat(
    query: str,
    stream: bool = False,
    agents: Optional[List[str]] = None,
    engine: Optional[str] = None,
    live: bool = False,
    thread_id: Optional[str] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {"user_input": query}
    if agents:
        body["agents"] = agents
    if engine:
        body["engine"] = engine
    if thread_id:
        body["thread_id"] = thread_id
    if not stream:
        _, out = request("POST", "/api/v1/chat", body, live)
        return out
    _, events = request("POST", "/api/v1/chat-stream", body, live)
    result = next((e["data"] for e in events if e.get("event") == "result"), None)
    error = next((e["data"] for e in events if e.get("event") == "error"), None)
    return {
        "progress": [e["data"] for e in events if e.get("event") == "progress"],
        "result": result,
        "error": error,
    }


# ───────────────────────── 内置功能检查 ─────────────────────────
VALID_VOTES = {"STRONG_BUY", "BUY", "HOLD", "REDUCE", "SELL", "STRONG_SELL"}


def _checks() -> List[Tuple[str, Callable[[], Optional[str]]]]:
    """每项返回 None 表示通过，否则返回失败原因。只依赖 fake 场景，结果确定。"""

    def expect(cond: Any, msg: str) -> Optional[str]:
        return None if cond else msg

    def chat_greeting():
        r = chat("你好")
        return expect(
            r.get("success")
            and r.get("status") == "completed"
            and not r.get("final_decision"),
            f"闲聊应直接完成且无决策: {r}",
        )

    def clarify():
        r = chat("帮我分析一下")
        return expect(
            r.get("status") == "waiting_for_clarification",
            f"识别不出股票应澄清: {r.get('status')}",
        )

    def analysis():
        r = chat("英伟达值得买吗")
        fd = r.get("final_decision") or {}
        agents = set(
            (r.get("route_info") or {}).get("agents") or r.get("selected_agents") or []
        )
        return expect(
            fd.get("final_vote") in VALID_VOTES
            and {"morefit", "risk-manager"} <= agents,
            f"多角色分析应有合法投票并包含基本面与风控: vote={fd.get('final_vote')} agents={agents}",
        )

    def reduce_vote():
        fd = chat("英伟达 减仓").get("final_decision") or {}
        return expect(
            fd.get("final_vote") == "REDUCE",
            f"全员减仓时最终应为 REDUCE: {fd.get('final_vote')}",
        )

    def degraded():
        r = chat("英伟达 降级")
        return expect(
            r.get("success")
            and (r.get("final_decision") or {}).get("final_vote") in VALID_VOTES,
            f"单个子 agent 失败不应拖垮整次分析: {r.get('status')}",
        )

    def citations():
        c = (chat("英伟达 引用").get("citations") or {}).get("morefit") or {}
        return expect(
            "E1" in (c.get("valid") or []) and "E99" in (c.get("invalid") or []),
            f"引用校验应识别 E1 有效、E99 无效: {c}",
        )

    def explicit_agents():
        r = chat("苹果值得买吗", agents=["morefit"])
        used = set(
            (r.get("route_info") or {}).get("agents") or r.get("selected_agents") or []
        )
        return expect(used == {"morefit"}, f"显式指定角色时只能用这些角色: {used}")

    def error_path():
        r = chat("英伟达 报错")
        return expect(
            r.get("status") == "error"
            and "Traceback" not in json.dumps(r, ensure_ascii=False),
            f"异常应转成结构化错误: {r.get('status')}",
        )

    def stream_events():
        s = chat("英伟达值得买吗", stream=True)
        stages = [p.get("stage") for p in s["progress"]]
        return expect(
            s["result"] is not None
            and "agent_start" in stages
            and "agent_done" in stages,
            f"流式应推送 agent 进度并以 result 结束: {stages}",
        )

    def bad_engine():
        r = chat("你好", engine="nope")
        return expect(r.get("success") is False, f"非法 engine 应返回错误: {r}")

    def market():
        _, zh = request("GET", "/api/v1/market?market=zh&limit=3")
        _, bad = request("GET", "/api/v1/market?market=jp")
        return expect(
            zh.get("success")
            and len(zh["stocks"]) == 3
            and bad.get("success") is False,
            "行情：zh 返回 3 条，未知市场报错",
        )

    def backtest():
        _, events = request(
            "POST", "/api/v1/backtest-stream", {"symbol": "NVDA", "initial_cash": 10000}
        )
        kinds = [e["event"] for e in events]
        final = events[-1]["data"] if events else {}
        return expect(
            kinds[0] == "start"
            and kinds[-1] == "final_result"
            and kinds.count("daily_update") == final.get("total_days"),
            f"回测流应为 start → daily_update×N → final_result: {kinds[:3]}…{kinds[-1:]}",
        )

    def skills_isolated():
        from pathlib import Path

        import api_server

        root = Path(api_server._agent_registry.SKILLS_DIR)
        return expect(
            "fingent_fake_" in str(root), f"fake 模式下 skills 应指向临时拷贝: {root}"
        )

    return [
        ("闲聊", chat_greeting),
        ("澄清", clarify),
        ("多角色分析", analysis),
        ("减仓投票", reduce_vote),
        ("子 agent 降级", degraded),
        ("财报引用校验", citations),
        ("显式指定角色", explicit_agents),
        ("错误路径", error_path),
        ("SSE 进度", stream_events),
        ("非法 engine", bad_engine),
        ("行情", market),
        ("回测流", backtest),
        ("skills 隔离", skills_isolated),
    ]


def run_checks(only: Optional[List[str]] = None) -> Dict[str, Any]:
    results = []
    for name, fn in _checks():
        if only and name not in only:
            continue
        try:
            reason = fn()
        except Exception as e:  # 检查本身崩溃也算失败
            reason = f"{type(e).__name__}: {e}"
        results.append({"check": name, "ok": reason is None, "reason": reason})
    return {
        "ok": all(r["ok"] for r in results),
        "passed": sum(r["ok"] for r in results),
        "total": len(results),
        "results": results,
    }


# ───────────────────────── 入口 ─────────────────────────
def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="fingent-cli", description=(__doc__ or "").split("\n\n")[0]
    )
    p.add_argument(
        "--live", action="store_true", help="走真实后端（真实 LLM 与数据源）"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("scenarios", help="列出 fake 场景关键字")

    pc = sub.add_parser("chat", help="一次对话")
    pc.add_argument("query")
    pc.add_argument(
        "--stream", action="store_true", help="走 /chat-stream，输出进度事件"
    )
    pc.add_argument("--agents", help="逗号分隔的角色名")
    pc.add_argument("--engine", choices=None, help="langgraph | agentic")
    pc.add_argument("--thread-id")

    pa = sub.add_parser("api", help="调用任意接口")
    pa.add_argument("method")
    pa.add_argument("path")
    pa.add_argument("--json", dest="body", help="请求体 JSON")

    sub.add_parser(
        "vote",
        help="加权投票（stdin: {agent: {vote, target_position_pct, confidence}}）",
    )

    pk = sub.add_parser("check", help="内置功能检查（只在 fake 模式下运行）")
    pk.add_argument("--only", help="逗号分隔的检查名")

    ps = sub.add_parser("serve", help="启动 fake 后端")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)
    ps.add_argument("--workdir", help="fake 模式的临时目录（默认自动创建）")

    a = p.parse_args(argv)

    if a.cmd == "scenarios":
        from devtools.fake.scenarios import scenario_table

        _emit(scenario_table())
        return 0

    if a.cmd == "chat":
        agents = (
            [x.strip() for x in a.agents.split(",") if x.strip()] if a.agents else None
        )
        out = chat(
            a.query,
            stream=a.stream,
            agents=agents,
            engine=a.engine,
            live=a.live,
            thread_id=a.thread_id,
        )
        _emit(out)
        failed = out.get("error") if a.stream else out.get("success") is False
        return 1 if failed else 0

    if a.cmd == "api":
        try:
            body = json.loads(a.body) if a.body else None
        except ValueError as e:
            sys.stderr.write(f"--json 不是合法 JSON: {e}\n")
            return 2
        status, out = request(a.method, a.path, body, a.live)
        _emit({"status": status, "body": out})
        return (
            0
            if status < 400
            and not (isinstance(out, dict) and out.get("success") is False)
            else 1
        )

    if a.cmd == "vote":
        from LLM.voting import weighted_vote

        try:
            results = json.load(sys.stdin)
        except ValueError as e:
            sys.stderr.write(f"stdin 不是合法 JSON: {e}\n")
            return 2
        _emit(weighted_vote(results))
        return 0

    if a.cmd == "check":
        if a.live:
            sys.stderr.write(
                "check 只在 fake 模式下运行（真实模型的结果不确定，用 Eval/ 评测）\n"
            )
            return 2
        only = [x.strip() for x in a.only.split(",")] if a.only else None
        report = run_checks(only)
        _emit(report)
        return 0 if report["ok"] else 1

    if a.cmd == "serve":
        import os

        import uvicorn

        if a.workdir:
            os.environ["FINGENT_FAKE_WORKDIR"] = a.workdir
        uvicorn.run(
            "devtools.fake:create_app",
            factory=True,
            host=a.host,
            port=a.port,
            log_level="warning",
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
