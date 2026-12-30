"""fake 模式：真实的 api_server + 写死的模型与外部数据。

用途：给前端探索测试（bombadil）、CLI 功能测试、本地演示提供一个确定性、不联网、不花钱的后端。
- 编排、任务图调度、投票、引用校验、SSE、鉴权、记忆库读写走的全是真实代码；
- 主 agent / 子 agent 换成脚本化模型（见 scenarios.py），工具、行情、回测换成固定数据（见 fixtures.py）；
- 两个引擎在 fake 模式下都由脚本化的 agentic 引擎执行（LangGraph 版依赖真实 LLM，无法脚本化），
  返回结构相同，`engine` 字段标为 "fake"。

副作用隔离：记忆库 / 会话库写到临时目录；skills 目录是临时拷贝（前端编辑 skill 不会改仓库文件）；
行情不落盘；模型连接测试不发请求。

入口：
    prepare_env()          # 必须在 import api_server 之前调用（记忆库路径等在 import 时读取）
    import api_server
    enable(api_server)
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
_STATE: dict = {}


def prepare_env(workdir: Optional[str] = None) -> Path:
    """设置 fake 模式需要的环境变量，返回本次运行的临时目录。"""
    base = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="fingent_fake_"))
    base.mkdir(parents=True, exist_ok=True)
    os.environ["FINGENT_FAKE"] = "1"
    os.environ["FINGENT_DATABASE_URL"] = f"sqlite:///{base / 'history.db'}"
    os.environ["FINGENT_ENV_FILE"] = str(base / ".env")
    os.environ["FINGENT_MEMORY_DB"] = str(base / "l3_memory.db")
    os.environ["FINGENT_AGENTIC_DB"] = str(base / "agentic.db")
    os.environ["FINGENT_AGENTIC_PERSIST_SKILLS"] = "false"
    os.environ["FINGENT_SENTINEL_DB"] = str(base / "sentinel.db")
    os.environ["FINGENT_OTEL"] = "0"
    os.environ["FINGENT_REQUIRE_LOGIN"] = "false"
    os.environ.setdefault("FINGENT_CHECKPOINTER", "memory")
    _STATE["workdir"] = base
    return base


def _isolate_skills(base: Path) -> Path:
    from LLM import registry, studio

    dst = base / "skills"
    if not dst.exists():
        shutil.copytree(ROOT / "LLM" / "skills", dst)
    registry.SKILLS_DIR = dst
    registry._REGISTRY = {}
    registry.discover_skills()
    studio.STUDIO_DIR = base / "studio"
    return dst


def build_runner(memory_manager: Any = None):
    from LLM.agentic import tools as tools_mod
    from LLM.agentic.runner import AgenticRunner
    from LLM.agentic.store import InMemoryMessageStore
    from LLM.registry import TOOL_CATALOG

    from devtools.fake.fixtures import fake_tool_catalog
    from devtools.fake.scenarios import orchestrator_model, subagent_model

    catalog = fake_tool_catalog(sorted(TOOL_CATALOG))
    tools_mod.tool_catalog = lambda: catalog  # type: ignore[assignment]
    return AgenticRunner(
        orchestrator_model(),
        subagent_model=subagent_model(),
        memory_manager=memory_manager,
        store=InMemoryMessageStore(),
        persist_skills=False,
    )


class FakeRunner:
    """包一层：把 engine 字段标成 fake，其余原样透传。"""

    def __init__(self, inner: Any):
        self.inner = inner

    async def run(self, *args: Any, **kwargs: Any) -> dict:
        # The scripted runner has no dependencies; accept the field so the UI can be tested.
        kwargs.pop("workflow", None)
        result = await self.inner.run(*args, **kwargs)
        result["engine"] = "fake"
        return result


def enable(api: Any) -> None:
    """把已 import 的 api_server 切换到 fake 模式（幂等）。"""
    if getattr(api, "_FAKE_ENABLED", False):
        return
    from fastapi.routing import APIRoute
    from sse_starlette import EventSourceResponse, ServerSentEvent

    from devtools.fake import fixtures

    base = _STATE.get("workdir") or prepare_env()
    _isolate_skills(base)
    runner = FakeRunner(build_runner(api.memory_manager))

    async def pick_runner(requested: Optional[str] = None):
        api.resolve_engine(requested)  # 非法 engine 仍按真实逻辑报错
        return runner

    async def fetch_market(market: str, limit: int) -> dict:
        return fixtures.market_payload(market, limit)

    async def no_prewarm() -> None:
        return None

    api.pick_runner = pick_runner
    api._fetch_market = fetch_market
    api._prewarm_market_cache = no_prewarm
    api._save_market_snapshot = lambda *a, **k: None
    api._MARKET_CACHE.clear()

    async def model_test(req):
        return {
            "success": True,
            "message": "连接成功（fake）",
            "model_response_preview": "Hi（fake）",
        }

    async def backtest_stream(req):
        sid, session = api.get_or_create_session(req.session_id)
        days = fixtures.backtest_days(req.symbol, req.initial_cash)

        async def gen():
            yield {
                "event": "start",
                "data": json.dumps(
                    {
                        "session_id": sid,
                        "symbol": req.symbol,
                        "message": "回测开始（fake）",
                        "period": {"start": req.start, "end": req.end},
                        "total_days": len(days),
                    },
                    ensure_ascii=False,
                ),
            }
            try:
                for row in days:
                    if session.cancelled:
                        yield {
                            "event": "cancelled",
                            "data": json.dumps(
                                {
                                    "message": "回测已取消",
                                    "total_days": row["day_number"] - 1,
                                },
                                ensure_ascii=False,
                            ),
                        }
                        return
                    yield {
                        "event": "daily_update",
                        "data": json.dumps(row, ensure_ascii=False),
                    }
                    await asyncio.sleep(0.05)
                start, end = req.initial_cash, days[-1]["portfolio_value"]
                last = next(
                    (d["signal"] for d in reversed(days) if "signal" in d), None
                )
                yield {
                    "event": "final_result",
                    "data": json.dumps(
                        {
                            "session_id": sid,
                            "symbol": req.symbol,
                            "start_value": start,
                            "end_value": end,
                            "pnl": end - start,
                            "return_pct": (end / start - 1) * 100 if start else 0.0,
                            "last_signal": last,
                            "total_days": len(days),
                            "analyzers": {
                                "drawdown": {"max": {"drawdown": 3.2}},
                                "sharpe": {"sharperatio": 1.1},
                            },
                        },
                        ensure_ascii=False,
                    ),
                }
            finally:
                session.done = True

        return EventSourceResponse(
            gen(),
            ping=15,
            ping_message_factory=lambda: ServerSentEvent(event="ping", data="{}"),
        )

    # 本模块启用了延迟注解，FastAPI 解析不了 "api.XxxRequest" 字符串，这里直接给真实类型
    model_test.__annotations__ = {"req": api.ModelTestRequest}
    backtest_stream.__annotations__ = {"req": api.BacktestRequest}

    overrides = {
        ("/api/v1/model/test", "POST"): model_test,
        ("/api/v1/backtest-stream", "POST"): backtest_stream,
    }
    app = api.app
    app.router.routes = [
        r
        for r in app.router.routes
        if not (
            isinstance(r, APIRoute) and any((r.path, m) in overrides for m in r.methods)
        )
    ]
    for (path, method), endpoint in overrides.items():
        app.add_api_route(path, endpoint, methods=[method])
    api._FAKE_ENABLED = True


def create_app():
    """uvicorn 工厂：`uvicorn devtools.fake:create_app --factory`。"""
    prepare_env(os.getenv("FINGENT_FAKE_WORKDIR"))
    import api_server

    enable(api_server)
    return api_server.app
