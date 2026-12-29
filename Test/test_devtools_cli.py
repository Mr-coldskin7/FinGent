"""devtools.cli：agent 用的功能测试入口。

fake 模式会改写 api_server 模块的全局状态，所以端到端用例在子进程里跑，不污染本进程的其他测试。
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from devtools.cli import parse_sse

ROOT = Path(__file__).resolve().parents[1]


def cli(*args: str, stdin: str | None = None) -> tuple[int, object]:
    p = subprocess.run(
        [sys.executable, "-m", "devtools.cli", *args],
        cwd=ROOT,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=180,
    )
    try:
        out = json.loads(p.stdout)
    except ValueError:
        out = p.stdout
    return p.returncode, out


def test_parse_sse_skips_ping_and_parses_json():
    text = 'event: progress\r\ndata: {"stage": "preprocess"}\r\n\r\nevent: ping\r\ndata: {}\r\n\r\nevent: result\r\ndata: plain\r\n\r\n'
    assert parse_sse(text) == [
        {"event": "progress", "data": {"stage": "preprocess"}},
        {"event": "result", "data": "plain"},
    ]


def test_builtin_checks_all_pass():
    code, report = cli("check")
    assert isinstance(report, dict), report
    failed = [r for r in report["results"] if not r["ok"]]
    assert code == 0 and not failed, failed


def test_chat_outputs_pure_json_with_decision():
    code, out = cli("chat", "英伟达 减仓")
    assert code == 0
    assert isinstance(out, dict) and out["final_decision"]["final_vote"] == "REDUCE"
    assert out["engine"] == "fake"


def test_api_exit_code_reflects_success_flag():
    code, out = cli("api", "GET", "/api/v1/market?market=jp")
    assert code == 1 and isinstance(out, dict) and out["body"]["success"] is False


def test_vote_reads_stdin():
    votes = {
        "a": {"vote": "BUY", "target_position_pct": 0.6, "confidence": 0.8},
        "b": {"vote": "BUY", "target_position_pct": 0.4, "confidence": 0.7},
    }
    code, out = cli("vote", stdin=json.dumps(votes))
    assert (
        code == 0
        and isinstance(out, dict)
        and out["final_vote"] in {"BUY", "STRONG_BUY"}
    )


@pytest.mark.parametrize(
    "args", [("api", "GET", "/x", "--json", "{bad"), ("--live", "check")]
)
def test_bad_usage_exits_2(args):
    code, _ = cli(*args, stdin="")
    assert code == 2
